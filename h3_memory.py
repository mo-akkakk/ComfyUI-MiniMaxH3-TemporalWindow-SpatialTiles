"""Memory for the Long Generation node: what a later window is shown from earlier in the same video.

  * stills: the first latent of a 17-frame block is a standalone still in H3's VAE, so a finished frame is reused
    as a reference picture without encoding it again. With a video VAE connected it is also decoded once, for the
    text encoder, which then sees it as the next <Picture N>;
  * voices: a piece of the finished soundtrack where one person speaks alone is reused as a reference audio
    (<Audio N>). The text encoder only ever gets the label of an audio, so no audio VAE is needed.

What each window gets follows from the windows and the timeline alone, so it is all planned before sampling."""

import re

CLIP_TOKENS = 5
BLOCK_FRAMES = 17
FPS = 24
AUDIO_TICKS = 40                    # audio latents per second
STILL_DELAY = 4                     # frames after a line's start before a still is taken: the cut may land a bit late
MAX_VOICES = 3                      # H3's limits for reference audio: 3 clips of 2-15 s, 15 s together
MIN_VOICE, MAX_VOICE_TOTAL = 2 * AUDIO_TICKS, 15 * AUDIO_TICKS

PICTURE_TAG = re.compile(r"<\s*Picture\s+(\d+)\s*>", re.IGNORECASE)
AUDIO_TAG = re.compile(r"<\s*Audio\s+\d+\s*>", re.IGNORECASE)
SPEAKER = re.compile(r"<\s*Subject\s+(\d+)\s*>|\(\s*S(\d+)\s*\)", re.IGNORECASE)
SPEAKER_ID = re.compile(r"\(\s*S(\d+)\s*\)", re.IGNORECASE)
SUBJECT = re.compile(r"<\s*Subject\s+(\d+)\s*>", re.IGNORECASE)
SPEECH = re.compile(r"<d>", re.IGNORECASE)


def line_spans(entries, total):
    """[(first frame, end frame)] that each timeline line has to itself. A line that starts inside the line before
    it and outlasts it ([0s-1s] then [0s-3.5s]) starts where that one ends; a line ends where the next one starts."""
    starts = []
    for i, (s, e, _) in enumerate(entries):
        start = 0.0 if i == 0 else s
        if i > 0:
            prev = entries[i - 1][1]
            if prev is not None and start < prev and (e is None or e > prev):
                start = prev
            start = max(start, starts[-1])
        starts.append(start)
    spans = []
    for i, (_, e, _) in enumerate(entries):
        end = starts[i + 1] if i + 1 < len(entries) else float("inf")
        end = end if e is None else min(end, e)
        spans.append((int(round(starts[i] * FPS)), total if end == float("inf") else min(total, int(round(end * FPS)))))
    return spans


def pictures_in(text):
    return {int(n) for n in PICTURE_TAG.findall(text or "")}


def still_candidates(entries, total):
    """[(latent token, pictures named by its line)] in order: the opening frame, then the first clean still of every
    later line. Without a timeline there is only the opening frame."""
    out = [(0, pictures_in(entries[0][2]) if entries else set())]
    for (start, end), (_, _, text) in list(zip(line_spans(entries, total), entries))[1:]:
        block = -(-(start + STILL_DELAY) // BLOCK_FRAMES)
        if block * BLOCK_FRAMES < end and block * CLIP_TOKENS > out[-1][0]:
            out.append((block * CLIP_TOKENS, pictures_in(text)))
    return out


def pick_stills(candidates, count, start, new, wanted):
    """Latent tokens of the stills for a window that starts at token `start` and makes new frames from token `new`.
    The opening frame comes first, then the newest of the others. Stills the window already carries are left out, and
    so are stills of other people only: their line names pictures, but none that this window's lines name (`wanted`)."""
    ok = [(t, pics) for t, pics in candidates if t < min(start, new)]
    first = [t for t, _ in ok if t == 0]
    rest = [t for t, pics in ok if t > 0 and not (pics and wanted and not pics & wanted)]
    room = max(0, count - len(first))
    return sorted((first + (rest[-room:] if room else []))[:count])


def speakers(text):
    """Numbers of the people who speak in a line, in order: the (SN), else the <Subject N>, before each <d>. Speech
    with no tag of its own goes on with the last speaker; None = nobody is named."""
    out, last = [], 0
    for m in SPEECH.finditer(text or ""):
        before, last = text[last:m.start()], m.end()
        tags = SPEAKER_ID.findall(before) or SUBJECT.findall(before)
        n = int(tags[-1]) if tags else (out[-1] if out else None)
        if n not in out:
            out.append(n)
    return out


def given_voices(prompt):
    """People whose voice the prompt already ties to a reference audio of the user's: named in one sentence with it."""
    out = set()
    for part in re.split(r"(?<=[.!?])\s+|\n", prompt or ""):
        if AUDIO_TAG.search(part) and not SPEECH.search(part):
            out |= {int(a or b) for a, b in SPEAKER.findall(part)}
    return out


def voice_bank(entries, total, made_until, ticks):
    """{speaker: (first tick, end tick, end frame)}: each person's first line of at least 2 s that they speak alone.
    made_until[i]: the frame where the window that is told line i ends (the rest of the line belongs to a window
    that was not told it). ticks: frames -> audio latents."""
    bank = {}
    for i, ((start, end), (_, _, text)) in enumerate(zip(line_spans(entries, total), entries)):
        who = speakers(text)
        end = min(end, made_until[i])
        if len(who) == 1 and who[0] is not None and who[0] not in bank and ticks(end) - ticks(start) >= MIN_VOICE:
            bank[who[0]] = (ticks(start), ticks(end), end)
    return bank


def pick_voices(bank, who, new_frame, start_frame, ticks, used_clips=0, used_ticks=0):
    """[(speaker, first tick, end tick)] for a window whose lines are spoken by `who`: those who spoke before its new
    frames, unless the window already carries that whole line. used_*: the reference audio connected by the user."""
    have = [n for n in who if n in bank and bank[n][2] <= new_frame and bank[n][0] < ticks(start_frame)]
    have = have[:max(0, MAX_VOICES - used_clips)]
    left = MAX_VOICE_TOTAL - used_ticks
    while have and left // len(have) < MIN_VOICE:
        have.pop()
    return [(n, bank[n][0], min(bank[n][1], bank[n][0] + left // len(have))) for n in have]


def memory_text(first_picture, n_stills, first_audio, who):
    """The prompt lines that tell H3 what the added pictures and voices are."""
    lines = []
    if n_stills:
        tags = ["<Picture {}>".format(first_picture + i) for i in range(n_stills)]
        names = tags[0] if n_stills == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]
        lines.append("{} {} of this same video. Everyone who was there keeps the same face, hair, clothes and "
                     "accessories, and the place, its light and its objects stay the same.".format(
                         names, "is an earlier moment" if n_stills == 1 else "are earlier moments"))
    for i, n in enumerate(who):
        lines.append("<Audio {}> is the voice timbre reference for <Subject {}>'s voice (S{}), who says only the words "
                     "written in the timeline.".format(first_audio + i, n, n))
    return "\n".join(lines)


def add_text(prompt, extra):
    """The memory lines go right after the prompt's own reference lines (its first paragraph, when that names a
    picture, video or audio), else at the top."""
    if not extra:
        return prompt
    head, sep, rest = prompt.partition("\n\n")
    if sep and re.search(r"<\s*(?:Picture|Video|Audio)\s+\d+\s*>", head, re.IGNORECASE):
        return head + "\n" + extra + sep + rest
    return extra + "\n\n" + prompt


def insert_images(seq, new, kind_of):
    """H3 takes references in the order images, videos, audio: new images go after the last image."""
    at = max([i + 1 for i, x in enumerate(seq) if kind_of(x) == "image"] or [0])
    return list(seq[:at]) + list(new) + list(seq[at:])


class WindowMemory:
    """What one window is given. pixels: the stills for the text encoder, or None (no VAE: latents only)."""

    def __init__(self, stills, voices, stills_seen):
        self.stills, self.voices, self.stills_seen = stills, voices, stills_seen
        self.latents, self.pixels, self.audio = [], [], []

    @property
    def in_text(self):
        """The window's prompt depends on finished frames or names a voice: encoded right before the window."""
        return bool(self.voices or (self.stills and self.stills_seen))

    def blocks(self, refs):
        """The window's reference blocks for the DiT, memory included."""
        imgs = [{"kind": "image", "latent": z, "latent_h": z.shape[-2], "latent_w": z.shape[-1]} for z in self.latents]
        auds = [{"kind": "audio", "ref_audio_t": a.shape[-1], "audio_latent": a} for a in self.audio]
        return insert_images(list(refs or []), imgs, lambda b: b["kind"]) + auds

    def items(self, items):
        """The same for the text encoder: (items, numbers of the first added picture and audio)."""
        first_pic = 1 + sum(1 for it in items if it["type"] == "image")
        first_aud = 1 + sum(1 for it in items if it["type"] == "audio")
        imgs = [{"type": "image", "data": p} for p in self.pixels]
        return insert_images(items, imgs, lambda it: it["type"]) + [{"type": "audio"} for _ in self.voices], first_pic, first_aud
