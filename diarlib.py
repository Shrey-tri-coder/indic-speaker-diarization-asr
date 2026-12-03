"""diarlib: ground-truth parsing, segment ops, text normalisation and metrics
for the Sarvam diarization + ASR assignment.

Conventions
-----------
* A "segment list" is a list of (start, end, speaker) tuples in seconds,
  relative to the start of the extracted clip.
* A "transcript" is a list of (start, end, speaker, text) tuples.
* Every metric is computed inside the UEM [0, clip_duration]. Overlapping
  speech is always scored (collar = 0, skip_overlap = False).
"""
from __future__ import annotations
import csv, re, json, math, unicodedata, collections, random
from dataclasses import dataclass, field
import numpy as np

# ----------------------------------------------------------------------------
# 1. Ground truth
# ----------------------------------------------------------------------------
_DIAR_RE = re.compile(r"Speaker\s+(\S+)\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]")
_ASR_RE = re.compile(r"^\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s*(.*)$", re.S)

@dataclass
class Clip:
    clip_id: str
    video_id: str
    url: str
    start_sec: float
    end_sec: float
    ref_turns: list = field(default_factory=list)   # (start, end, spk, text)

    @property
    def duration(self):
        return self.end_sec - self.start_sec

    def ref_segments(self, clip_to_uem=True):
        segs = [(s, e, k) for s, e, k, _ in self.ref_turns]
        return clip_segments(segs, 0.0, self.duration) if clip_to_uem else segs

    def ref_transcript(self, clip_to_uem=True):
        """Reference turns with text. Turns that start after the clip end are
        dropped (their audio is not in the clip); straddling turns are kept."""
        if not clip_to_uem:
            return list(self.ref_turns)
        return [(s, min(e, self.duration), k, t) for s, e, k, t in self.ref_turns if s < self.duration]


def _parse_diar(s):
    return [(m.group(1), float(m.group(2)), float(m.group(3))) for m in _DIAR_RE.finditer(s or "")]


def _parse_asr(s):
    out = []
    for part in (s or "").split(" | "):
        m = _ASR_RE.match(part)
        if m:
            out.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
        elif out:  # a literal " | " inside a transcript
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + " | " + part)
    return out


def load_clips(csv_path):
    clips = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d, a = _parse_diar(r["diarization_segments"]), _parse_asr(r["asr_segments"])
            assert len(d) == len(a), f"{r['video_id']}: {len(d)} turns vs {len(a)} transcripts"
            turns = [(s, e, spk, a[i][2]) for i, (spk, s, e) in enumerate(d)]
            st = float(r["start_sec"])
            clips.append(Clip(clip_id=f"{r['video_id']}_{int(st)}", video_id=r["video_id"],
                              url=r["youtube_link"], start_sec=st, end_sec=float(r["end_sec"]),
                              ref_turns=turns))
    return clips


SCRIPT2LANG = {"DEVANAGARI": None, "GUJARATI": "gu", "TELUGU": "te", "TAMIL": "ta",
               "KANNADA": "kn", "ORIYA": "or", "BENGALI": "bn", "GURMUKHI": "pa",
               "MALAYALAM": "ml"}
_MR = re.compile(r"(?<!\S)(आहे|आणि|नाही|मी|आम्ही|तुम्ही|आहेत|होतं|काय)(?!\S)")
_HI = re.compile(r"(?<!\S)(है|और|नहीं|मैं|हम|आप|हैं|था|क्या)(?!\S)")


def reference_language(clip):
    """Language of a clip inferred from the *reference* transcript script.
    Used ONLY for scoring / stratifying (e.g. LID accuracy), never as input."""
    txt = " ".join(t for *_, t in clip.ref_turns)
    c = collections.Counter(unicodedata.name(ch, "? ?").split()[0] for ch in txt if ch.isalpha())
    c.pop("LATIN", None)
    if not c:
        return "unk"
    sc = c.most_common(1)[0][0]
    if sc == "DEVANAGARI":
        return "mr" if len(_MR.findall(txt)) > len(_HI.findall(txt)) else "hi"
    return SCRIPT2LANG.get(sc, "unk")


def dev_test_split(clips, n_dev=20, seed=0):
    """Language-stratified dev/test split. Hyper-parameters are tuned on dev
    only; every reported improvement is measured on test."""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for c in clips:
        by[reference_language(c)].append(c.clip_id)
    langs = sorted(by)
    for l in langs:
        by[l].sort(); rng.shuffle(by[l])
    dev = []
    # round-robin over languages so dev covers every language
    i = 0
    while len(dev) < n_dev:
        l = langs[i % len(langs)]
        if by[l]:
            dev.append(by[l].pop())
        i += 1
    return set(dev)

# ----------------------------------------------------------------------------
# 2. Segment operations
# ----------------------------------------------------------------------------

def clip_segments(segs, lo, hi):
    out = []
    for s, e, k in segs:
        s2, e2 = max(s, lo), min(e, hi)
        if e2 > s2:
            out.append((s2, e2, k))
    return out


def merge_same_speaker(segs, max_gap=0.0, max_len=None):
    """Merge consecutive segments of the same speaker separated by <= max_gap.
    Overlapping same-speaker segments are always merged (this also fixes the
    136 self-overlapping reference turns)."""
    by = collections.defaultdict(list)
    for s, e, k in segs:
        by[k].append([s, e])
    out = []
    for k, L in by.items():
        L.sort()
        cur = L[0][:]
        for s, e in L[1:]:
            if s - cur[1] <= max_gap and (max_len is None or e - cur[0] <= max_len):
                cur[1] = max(cur[1], e)
            else:
                out.append((cur[0], cur[1], k)); cur = [s, e]
        out.append((cur[0], cur[1], k))
    return sorted(out)


def drop_short(segs, min_dur):
    return [x for x in segs if x[1] - x[0] >= min_dur]


def relabel(segs, prefix="S"):
    m = {}
    out = []
    for s, e, k in sorted(segs):
        if k not in m:
            m[k] = f"{prefix}{len(m)}"
        out.append((s, e, m[k]))
    return out


def speaker_durations(segs):
    d = collections.Counter()
    for s, e, k in segs:
        d[k] += e - s
    return d


def to_frames(segs, duration, res=0.01, speakers=None):
    speakers = speakers or sorted({k for *_, k in segs})
    T = int(math.ceil(duration / res))
    M = np.zeros((len(speakers), T), dtype=bool)
    idx = {k: i for i, k in enumerate(speakers)}
    for s, e, k in segs:
        if k in idx:
            M[idx[k], int(round(s / res)):int(round(e / res))] = True
    return M, speakers


def from_frames(M, speakers, res=0.01):
    out = []
    for i, k in enumerate(speakers):
        x = np.concatenate([[0], M[i].astype(np.int8), [0]])
        d = np.diff(x)
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            out.append((s * res, e * res, k))
    return sorted(out)


def exclusive(segs, duration, res=0.01):
    """One speaker per frame. In overlapped frames keep the speaker whose
    *segment* is shortest (the interjector), because the long-turn speaker's
    words survive anyway in the rest of their turn, whereas a backchannel is
    lost entirely if it is overwritten. ('shortest' vs 'longest' is ablated.)"""
    return _exclusive(segs, duration, res, prefer="shortest")


def _exclusive(segs, duration, res=0.01, prefer="shortest"):
    if not segs:
        return []
    speakers = sorted({k for *_, k in segs})
    T = int(math.ceil(duration / res))
    owner = np.full(T, -1, dtype=np.int32)
    best = np.full(T, np.inf if prefer == "shortest" else -np.inf)
    idx = {k: i for i, k in enumerate(speakers)}
    for s, e, k in segs:
        a, b = int(round(s / res)), int(round(e / res))
        L = e - s
        sl = slice(a, b)
        better = best[sl] > L if prefer == "shortest" else best[sl] < L
        owner[sl] = np.where(better, idx[k], owner[sl])
        best[sl] = np.where(better, L, best[sl])
    M = np.zeros((len(speakers), T), dtype=bool)
    for i in range(len(speakers)):
        M[i] = owner == i
    return from_frames(M, speakers, res)


def split_long(segs, max_len=29.0, energy=None, sr=16000):
    """Split segments longer than max_len (Whisper / Saaras REST limit 30 s).
    If a waveform is given, cut at the lowest-energy 20 ms frame within the
    last third of each window so words are not cut in half."""
    out = []
    for s, e, k in segs:
        while e - s > max_len:
            cut = s + max_len
            if energy is not None:
                lo, hi = s + max_len * 0.66, s + max_len
                a, b = int(lo * sr), int(hi * sr)
                w = energy[a:b]
                if len(w) > 320:
                    fr = w[: len(w) // 320 * 320].reshape(-1, 320)
                    cut = lo + (np.argmin((fr.astype(np.float32) ** 2).mean(1)) * 320 + 160) / sr
            out.append((s, cut, k)); s = cut
        out.append((s, e, k))
    return out


def pad_segments(segs, pad, duration):
    return [(max(0.0, s - pad), min(duration, e + pad), k) for s, e, k in segs]


def postprocess(segs, duration, min_seg=0.0, fill_gap=0.0, min_spk_dur=0.0, min_spk_frac=0.0):
    """Generic diarization clean-up (hyper-parameters tuned on the dev split):
    * drop speakers that talk < max(min_spk_dur, min_spk_frac * total speech)
      -> their turns are re-assigned to the speaker who talks right before
         (spurious clusters are usually a fragment of a neighbour);
    * fill same-speaker gaps <= fill_gap;
    * drop segments shorter than min_seg."""
    if not segs:
        return segs
    dur = speaker_durations(segs)
    total = sum(dur.values())
    thr = max(min_spk_dur, min_spk_frac * total)
    keep = {k for k, v in dur.items() if v >= thr} or {max(dur, key=dur.get)}
    out = []
    srt = sorted(segs)
    for i, (s, e, k) in enumerate(srt):
        if k not in keep:
            prev = [x for x in out if x[2] in keep]
            if prev:
                k = prev[-1][2]
            else:
                nxt = [x for x in srt[i + 1:] if x[2] in keep]
                if not nxt:
                    continue
                k = nxt[0][2]
        out.append((s, e, k))
    out = merge_same_speaker(out, max_gap=fill_gap)
    return drop_short(out, min_seg)


def read_rttm(path):
    segs = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                s, d = float(p[3]), float(p[4])
                segs[p[1]].append((s, s + d, p[7]))
    return dict(segs)


def write_rttm(path, file_id, segs):
    with open(path, "w") as f:
        for s, e, k in sorted(segs):
            if round(e - s, 3) > 0:          # a 0.000 duration line makes dover-lap reject the whole file
                f.write(f"SPEAKER {file_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n")

# ----------------------------------------------------------------------------
# 3. Text normalisation (the reference uses "native(gloss)" annotations)
# ----------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^<>]{1,40}>")                  # <noise>, <laughter>, <unintelligible> ...
_GLOSS_RE = re.compile(r"(\S+?)\(([^()]*)\)(\S*)")      # कॉफी(coffee)  सीसीबीके(CCBK)-वर  ನ್ಯೂಸ್ನ(News-ನ)
_BRACKET_RE = re.compile(r"\[([^\[\]]{1,40})\]")         # [so]  -> so
_ZW = dict.fromkeys(map(ord, "​‌‍﻿­"), None)
_DIGIT_MAP = {}
for _blk in (0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66):
    for _d in range(10):
        _DIGIT_MAP[_blk + _d] = ord("0") + _d


def _clean_token(t):
    t = unicodedata.normalize("NFC", t).translate(_ZW).translate(_DIGIT_MAP).lower()
    # strip punctuation & symbols but keep combining marks (vowel signs, viramas)
    t = "".join(ch for ch in t if not unicodedata.category(ch)[0] in "PSZ" or ch in "'")
    return t.strip("'")


def normalize_hyp(text):
    """ASR output -> list of tokens."""
    text = _TAG_RE.sub(" ", text or "")
    text = re.sub(r"[-–—/]", " ", text)
    return [t for t in (_clean_token(x) for x in text.split()) if t]


def normalize_ref(text, mode="gloss"):
    """Reference -> list of tokens, each a tuple of acceptable alternatives
    (first element is the canonical native-script form).

    mode='gloss'  : a glossed word X(Y) is correct if the hypothesis says X
                    (native script) OR Y (Latin / digits). This is fair to
                    systems that output English loanwords in Latin script and
                    numbers as digits (Saaras, Whisper) as well as to systems
                    that output everything in native script (IndicConformer).
    mode='native' : strict, only X is accepted.
    """
    text = _TAG_RE.sub(" ", text or "")
    text = _BRACKET_RE.sub(lambda m: " " + m.group(1) + " ", text)
    out = []
    pos = 0
    for m in _GLOSS_RE.finditer(text):
        out.extend((x,) for x in normalize_hyp(text[pos:m.start()]))
        native, gloss, suffix = m.group(1), m.group(2), m.group(3)
        tail = []
        if suffix[:1] in "-–—/":          # सीसीबीके(CCBK)-वर -> [सीसीबीके|ccbk] [वर]
            tail, suffix = normalize_hyp(suffix), ""
        nat = normalize_hyp(native + suffix)
        alts = []
        if mode == "gloss" and gloss.strip():
            g = gloss.strip()
            # 'News-ನ' -> 'news', 'newsನ'; multi-word glosses can only match natively
            if " " not in g:
                gs = re.split(r"[-–]", g)
                alts += [_clean_token("".join(gs) + suffix), _clean_token(gs[0])]
                if suffix:
                    alts.append(_clean_token(gs[0] + suffix))
        if len(nat) == 1:
            out.append(tuple(dict.fromkeys([nat[0]] + [a for a in alts if a])))
        else:
            out.extend((x,) for x in nat)
        out.extend((x,) for x in tail)
        pos = m.end()
    out.extend((x,) for x in normalize_hyp(text[pos:]))
    return [t for t in out if t and t[0]]


def strip_gloss(text, keep="native"):
    """Test helper: render a reference string the way an ideal ASR system would
    ('native' keeps X of X(Y); 'gloss' keeps Y)."""
    f = (lambda m: m.group(1) + m.group(3)) if keep == "native" else (lambda m: m.group(2) + m.group(3))
    return _BRACKET_RE.sub(lambda m: m.group(1), _GLOSS_RE.sub(f, _TAG_RE.sub(" ", text)))


def canonicalize(ref_tokens_by_spk, hyp_tokens_by_spk):
    """Map every hypothesis token that matches an alternative of some reference
    token to that token's canonical form, so plain string edit distance can be
    used (fast, and compatible with meeteval). If an alternative string maps to
    several canonical forms, the most frequent one wins."""
    votes = collections.defaultdict(collections.Counter)
    for toks in ref_tokens_by_spk.values():
        for alts in toks:
            for a in alts:
                votes[a][alts[0]] += 1
    amap = {a: c.most_common(1)[0][0] for a, c in votes.items()}
    ref = {k: [alts[0] for alts in v] for k, v in ref_tokens_by_spk.items()}
    hyp = {k: [amap.get(t, t) for t in v] for k, v in hyp_tokens_by_spk.items()}
    return ref, hyp

# ----------------------------------------------------------------------------
# 4. Word-level metrics
# ----------------------------------------------------------------------------
from rapidfuzz.distance import Levenshtein as _Lev
from scipy.optimize import linear_sum_assignment as _lsa


def _seq_ids(*seqs):
    vocab = {}
    return [[vocab.setdefault(t, len(vocab)) for t in s] for s in seqs]


def edit_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    x, y = _seq_ids(a, b)
    return _Lev.distance(x, y)


def cp_error(ref_by_spk, hyp_by_spk):
    """Concatenated minimum-permutation errors (CHiME-6 cpWER).
    Returns (errors, n_ref, assignment)."""
    R, H = list(ref_by_spk), list(hyp_by_spk)
    n = max(len(R), len(H))
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            r = ref_by_spk[R[i]] if i < len(R) else []
            h = hyp_by_spk[H[j]] if j < len(H) else []
            C[i, j] = edit_distance(r, h)
    ri, ci = _lsa(C)
    errs = C[ri, ci].sum()
    assign = {R[i]: H[j] for i, j in zip(ri, ci) if i < len(R) and j < len(H)}
    n_ref = sum(len(v) for v in ref_by_spk.values())
    return float(errs), n_ref, assign


def _words_with_spk(transcript, norm):
    """Flatten a transcript into time-ordered (token, speaker) pairs."""
    out = []
    for s, e, k, t in sorted(transcript, key=lambda x: (x[0], x[1])):
        out.extend((w, k) for w in norm(t))
    return out


def score_transcript(ref_tr, hyp_tr, ref_mode="gloss"):
    """All word-level metrics for one clip.
    ref_tr / hyp_tr : lists of (start, end, speaker, text)
    Returns dict with cpWER, cpCER, WDER, WER (speaker-agnostic) components."""
    ref_w = _words_with_spk(ref_tr, lambda t: normalize_ref(t, ref_mode))
    hyp_w = _words_with_spk(hyp_tr, normalize_hyp)
    # canonicalise alternatives
    rb, hb = collections.defaultdict(list), collections.defaultdict(list)
    for w, k in ref_w:
        rb[k].append(w)
    for w, k in hyp_w:
        hb[k].append(w)
    rb_c, hb_c = canonicalize(rb, hb)
    _, amap_h = canonicalize({"_": [w for w, _ in ref_w]}, {"_": [w for w, _ in hyp_w]})
    ref_flat = [(w[0], k) for w, k in ref_w]
    hyp_flat = list(zip(amap_h["_"], [k for _, k in hyp_w]))

    # cpWER
    e_cp, n_ref, assign = cp_error(rb_c, hb_c)
    # cpCER (characters, spaces removed) - more informative for agglutinative Dravidian languages
    rc = {k: list("".join(v)) for k, v in rb_c.items()}
    hc = {k: list("".join(v)) for k, v in hb_c.items()}
    e_cc, n_refc, _ = cp_error(rc, hc)

    # speaker-agnostic WER + WDER from one alignment
    rt, ht = [w for w, _ in ref_flat], [w for w, _ in hyp_flat]
    x, y = _seq_ids(rt, ht)
    ops = _Lev.editops(x, y) if rt and ht else []
    S = D = I = 0
    sub_or_del_ref, ins_hyp = set(), set()
    pairs = []  # (ref_idx, hyp_idx) for correct + substituted words
    for op in ops:
        if op.tag == "replace":
            S += 1
        elif op.tag == "delete":
            D += 1
        else:
            I += 1
    if rt and ht:
        # walk the alignment to collect matched/substituted pairs
        for blk in _Lev.opcodes(x, y):
            if blk.tag in ("equal", "replace"):
                n = min(blk.src_end - blk.src_start, blk.dest_end - blk.dest_start)
                pairs += [(blk.src_start + i, blk.dest_start + i) for i in range(n)]
    else:
        D, I = len(rt), len(ht)
    # WDER (Shafey et al., 2019): fraction of aligned (correct or substituted)
    # words whose hypothesised speaker != reference speaker, under the speaker
    # mapping that maximises agreement (Hungarian on co-occurrence counts).
    wder_err, n_pairs = 0, len(pairs)
    if pairs:
        Rs = sorted({ref_flat[i][1] for i, _ in pairs}); Hs = sorted({hyp_flat[j][1] for _, j in pairs})
        Co = np.zeros((len(Rs), len(Hs)))
        for i, j in pairs:
            Co[Rs.index(ref_flat[i][1]), Hs.index(hyp_flat[j][1])] += 1
        ri, ci = _lsa(-Co)
        wder_err = n_pairs - Co[ri, ci].sum()
    return dict(n_ref_words=n_ref, cp_err=e_cp, cpWER=e_cp / max(n_ref, 1),
                n_ref_chars=n_refc, cpc_err=e_cc, cpCER=e_cc / max(n_refc, 1),
                wer_err=S + D + I, WER=(S + D + I) / max(len(rt), 1), S=S, D=D, I=I,
                wder_err=float(wder_err), n_aligned=n_pairs,
                WDER=wder_err / n_pairs if n_pairs else float("nan"),
                n_ref_spk_text=len(rb_c), n_hyp_spk_text=len([k for k, v in hb_c.items() if v]))

# ----------------------------------------------------------------------------
# 5. Diarization metrics (pyannote.metrics, overlap scored, no collar)
# ----------------------------------------------------------------------------

def _annotation(segs, uri="x"):
    from pyannote.core import Annotation, Segment
    a = Annotation(uri=uri)
    for i, (s, e, k) in enumerate(segs):
        if e > s:
            a[Segment(s, e), i] = k
    return a.support()   # merges same-speaker overlaps / contiguous turns


def score_diarization(ref_segs, hyp_segs, duration, uri="x"):
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
    uem = Timeline([Segment(0, duration)])
    ref, hyp = _annotation(ref_segs, uri), _annotation(clip_segments(hyp_segs, 0, duration), uri)
    der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    d = der(ref, hyp, uem=uem, detailed=True)
    jer = JaccardErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=uem)
    n_ref = len(ref.labels())
    n_hyp = len([k for k, v in speaker_durations(clip_segments(hyp_segs, 0, duration)).items() if v > 0])
    # overlap detection quality (frame level, 10 ms)
    Mr, _ = to_frames(ref_segs, duration); Mh, _ = to_frames(clip_segments(hyp_segs, 0, duration), duration)
    T = min(Mr.shape[1], Mh.shape[1]) if Mh.size else Mr.shape[1]
    ro = Mr[:, :T].sum(0) > 1
    ho = (Mh[:, :T].sum(0) > 1) if Mh.size else np.zeros(T, bool)
    # DER restricted to overlap / non-overlap reference regions
    ovl_tl = Timeline([Segment(s * 0.01, e * 0.01) for s, e in _runs(ro)]).support()
    single_tl = uem.extrude(ovl_tl) if len(ovl_tl) else uem
    d_ovl = der(ref, hyp, uem=ovl_tl, detailed=True) if len(ovl_tl) else None
    d_sgl = der(ref, hyp, uem=single_tl, detailed=True)
    return dict(
        total=d["total"], miss=d["missed detection"], fa=d["false alarm"], conf=d["confusion"],
        DER=d["diarization error rate"], JER=jer, n_ref_spk=n_ref, n_hyp_spk=n_hyp,
        spk_count_correct=int(n_ref == n_hyp), spk_count_err=n_hyp - n_ref,
        ovl_ref_s=float(ro.sum() * 0.01), ovl_hyp_s=float(ho.sum() * 0.01),
        ovl_recall=float((ro & ho).sum() / max(ro.sum(), 1)),
        ovl_precision=float((ro & ho).sum() / max(ho.sum(), 1)),
        ovl_total=d_ovl["total"] if d_ovl else 0.0,
        ovl_err=(d_ovl["missed detection"] + d_ovl["false alarm"] + d_ovl["confusion"]) if d_ovl else 0.0,
        sgl_total=d_sgl["total"],
        sgl_err=d_sgl["missed detection"] + d_sgl["false alarm"] + d_sgl["confusion"],
    )


def _runs(mask):
    x = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(x)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

# ----------------------------------------------------------------------------
# 6. Aggregation & statistics
# ----------------------------------------------------------------------------

def corpus_diar(df):
    """Micro (time-weighted) corpus metrics from per-clip rows."""
    tot = df["total"].sum()
    return dict(DER=(df.miss.sum() + df.fa.sum() + df.conf.sum()) / tot,
                miss=df.miss.sum() / tot, fa=df.fa.sum() / tot, conf=df.conf.sum() / tot,
                JER_mean=df.JER.mean(), spk_acc=df.spk_count_correct.mean(),
                spk_mae=df.spk_count_err.abs().mean(),
                over=(df.spk_count_err > 0).mean(), under=(df.spk_count_err < 0).mean(),
                DER_ovl=df.ovl_err.sum() / max(df.ovl_total.sum(), 1e-9),
                DER_single=df.sgl_err.sum() / df.sgl_total.sum(),
                ovl_recall=(df.ovl_recall * df.ovl_ref_s).sum() / max(df.ovl_ref_s.sum(), 1e-9),
                n=len(df))


def corpus_asr(df):
    return dict(cpWER=df.cp_err.sum() / df.n_ref_words.sum(),
                cpCER=df.cpc_err.sum() / df.n_ref_chars.sum(),
                WER=df.wer_err.sum() / df.n_ref_words.sum(),
                WDER=df.wder_err.sum() / max(df.n_aligned.sum(), 1),
                n=len(df))


def paired_stats(base, new, n_boot=2000, seed=0):
    """Per-clip paired comparison: mean delta, bootstrap 95% CI, #clips improved,
    Wilcoxon signed-rank p-value. base/new: aligned 1-D arrays (lower = better)."""
    from scipy.stats import wilcoxon
    base, new = np.asarray(base, float), np.asarray(new, float)
    m = ~(np.isnan(base) | np.isnan(new))
    base, new = base[m], new[m]
    d = new - base
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    try:
        p = wilcoxon(new, base).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return dict(mean_delta=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                improved=int((d < 0).sum()), worse=int((d > 0).sum()), same=int((d == 0).sum()),
                n=len(d), wilcoxon_p=p)
