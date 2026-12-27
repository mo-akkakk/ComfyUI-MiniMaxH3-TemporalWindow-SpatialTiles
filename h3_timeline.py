"""Video Regenerate/Extend: parts of several videos, laid out on one timeline in js/timeline_editor.js, frozen in a
MiniMax H3 latent. Everything between them is generated. The freezing itself is h3_extend.freeze_clips.

The timeline is JSON: {"version": 2, "total": 277, "clips": [{"src": 1, "in": 0, "start": 0, "len": 102}, ...]}
  total  length of the video (17k+5)
  src    the video's number (video_1 is 1)
  in     first frame used of that video (any frame)
  start  where the part starts on the timeline (a multiple of 17)
  len    its length: 1, 17k or 17k+5 frames
"tracks", also in it, is only for the editor: the clips on each video's track, before the higher tracks cover the lower.
"""

import json
import logging
import os
import uuid
from fractions import Fraction

import torch

import comfy.utils

from .h3_extend import freeze_clips, snap_frames
from .h3_windows import FPS, tokens_for_frames

NAME = "Minimax H3 Video Regenerate/Extend"
MAX_VIDEOS = 9
THUMB_HEIGHT = 90
THUMB_EVERY = 8         # one thumbnail every 8 frames
PROXY_WIDTH = 768


def parse_timeline(text):
    """(total, clips sorted by start) of the timeline JSON, checked."""
    if not (text or "").strip():
        raise ValueError("{}: there is no timeline yet. Click 'Open timeline editor' on the node, mark the parts to "
                         "regenerate, and Save.".format(NAME))
    try:
        data = json.loads(text)
        total = int(data["total"])
        clips = [{k: int(c[k]) for k in ("src", "in", "start", "len")} for c in data["clips"]]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError("{}: the saved timeline cannot be read ({}). Open the editor and Save it again.".format(NAME, e))
    if total < 5 or total % 17 != 5:
        raise ValueError("{}: the timeline is {} frames, but H3 videos are 17k+5 frames (22, 39, 56...).".format(NAME, total))
    clips.sort(key=lambda c: c["start"])
    end = 0
    for c in clips:
        what = "the part at frame {}".format(c["start"])
        if c["start"] < 0 or c["start"] % 17 or c["in"] < 0 or c["len"] < 1 or snap_frames(c["len"]) != c["len"]:
            raise ValueError("{}: {} is not on H3's 17-frame blocks. Open the editor and Save it again.".format(NAME, what))
        if c["start"] < end:
            raise ValueError("{}: {} overlaps the part before it.".format(NAME, what))
        end = c["start"] + c["len"]
        if end > total:
            raise ValueError("{}: {} runs past the end of the {}-frame timeline.".format(NAME, what, total))
    if sum(c["len"] for c in clips) >= total:
        raise ValueError("{}: every frame is kept, so there is nothing to generate. Open the editor and mark a part to "
                         "regenerate, or make the timeline longer.".format(NAME))
    return total, clips


def resize_latent(latent, total):
    """The latent at the timeline's length. A latent of another length is replaced by an empty one of the same size."""
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5:
        raise ValueError("{} needs a MiniMax H3 audio+video latent (from Image to Video, Reference to Video or Empty "
                         "MiniMax H3 AV Latent).".format(NAME))
    v = samples.tensors[0]
    if v.shape[2] == tokens_for_frames(total):
        return latent
    if bool(v.any()):
        logging.warning("{}: the latent is not empty and has another length than the timeline; an empty one is used."
                        .format(NAME))
    out = latent.copy()
    out.pop("noise_mask", None)
    out["samples"] = _empty_av_latent(v.shape[4] * 16, v.shape[3] * 16, total, v.shape[0])[0]["samples"]
    return out


def audio_part(audio, first, frames):
    """The sound of `frames` video frames from frame `first`, plus up to 1 s after them so the VAE sees past the cut."""
    if audio is None:
        return None
    sr = audio["sample_rate"]
    a = round(first / FPS * sr)
    wave = audio["waveform"][..., a:a + round((frames / FPS + 1.0) * sr)]
    return {"waveform": wave, "sample_rate": sr} if wave.shape[-1] >= sr // FPS else None


def build(latent, vae, text, videos, audios, audio_vae=None):
    """The latent of the timeline: its parts frozen, the rest to generate."""
    total, parts = parse_timeline(text)
    clips = []
    for c in parts:
        video = videos.get(c["src"])
        if video is None:
            raise ValueError("{}: the timeline uses video_{}, which is not connected.".format(NAME, c["src"]))
        if c["in"] + c["len"] > video.shape[0]:
            raise ValueError("{}: the timeline uses frames {}-{} of video_{}, which now has only {}. Open the editor "
                             "and Save it again.".format(NAME, c["in"], c["in"] + c["len"] - 1, c["src"], video.shape[0]))
        clips.append({"name": "video_{} from its frame {}".format(c["src"], c["in"]),
                      "video": video[c["in"]:c["in"] + c["len"]],
                      "audio": audio_part(audios.get(c["src"]), c["in"], c["len"]),
                      "position": "custom", "frame_idx": c["start"]})
    if audio_vae is None and any(c["audio"] is not None for c in clips):
        raise ValueError("{}: connect audio_vae to keep the videos' sound.".format(NAME))
    latent = resize_latent(latent, total)
    if not clips:
        logging.info("{}: no part is kept; all {} frames are generated.".format(NAME, total))
        out = latent.copy()
        out.pop("noise_mask", None)
        return out
    return freeze_clips(latent, vae, clips, audio_vae)[0]


# --- what the editor shows: a small playable copy, thumbnails and the waveform of each video -------------------------

def _small(frames, height, width):
    x = comfy.utils.common_upscale(frames[..., :3].movedim(-1, 1).float(), width, height, "area", "disabled")
    return (x.movedim(1, -1).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def write_proxy(path, video, audio):
    """An H.264/AAC mp4 at 24 fps, small, with a keyframe every 6 frames so that scrubbing is quick."""
    import av
    n, h, w = video.shape[:3]
    pw = min(PROXY_WIDTH, w) // 2 * 2
    ph = max(2, round(h * pw / w / 2) * 2)
    with av.open(path, "w", options={"movflags": "faststart"}) as f:
        vs = f.add_stream("libx264", rate=FPS, options={"crf": "23", "preset": "veryfast", "g": "6", "bf": "0"})
        vs.width, vs.height, vs.pix_fmt, vs.time_base = pw, ph, "yuv420p", Fraction(1, FPS)
        aus = f.add_stream("aac", rate=48000, layout="stereo") if audio is not None else None
        for i in range(0, n, 16):
            for k, img in enumerate(_small(video[i:i + 16], ph, pw)):
                fr = av.VideoFrame.from_ndarray(img, format="rgb24")
                fr.pts, fr.time_base = i + k, Fraction(1, FPS)
                f.mux(vs.encode(fr))
        f.mux(vs.encode())
        if aus is not None:
            sr = int(audio["sample_rate"])
            wave = audio["waveform"][0, :2, :round(n / FPS * sr)].float().cpu()
            fr = av.AudioFrame.from_ndarray(wave.contiguous().numpy(), format="fltp",
                                            layout="mono" if wave.shape[0] == 1 else "stereo")
            fr.sample_rate, fr.pts, fr.time_base = sr, 0, Fraction(1, sr)
            rs = av.AudioResampler(format="fltp", layout="stereo", rate=48000, frame_size=aus.frame_size or 1024)
            for out in rs.resample(fr) + rs.resample(None):
                f.mux(aus.encode(out))
            f.mux(aus.encode())


def write_thumbs(path, video):
    from PIL import Image
    h, w = video.shape[1:3]
    tw = max(2, round(w * THUMB_HEIGHT / h))
    thumbs = _small(video[::THUMB_EVERY], THUMB_HEIGHT, tw)
    # rows of 50, because browsers do not load very wide pictures
    cols = min(50, len(thumbs))
    sheet = Image.new("RGB", (tw * cols, THUMB_HEIGHT * ((len(thumbs) + cols - 1) // cols)))
    for i, t in enumerate(thumbs):
        sheet.paste(Image.fromarray(t), (i % cols * tw, i // cols * THUMB_HEIGHT))
    sheet.save(path, quality=80)
    return {"width": tw, "height": THUMB_HEIGHT, "cols": cols, "every": THUMB_EVERY}


def peaks(audio, frames):
    """Loudest sample of each video frame, 0-1."""
    sr = audio["sample_rate"]
    wave = audio["waveform"][0].abs().amax(0).float().cpu()
    out = []
    for i in range(frames):
        part = wave[round(i * sr / FPS):round((i + 1) * sr / FPS)]
        out.append(round(min(1.0, float(part.max())), 3) if part.numel() else 0.0)
    return out


def read_videos(videos, audios):
    """Files and facts the editor needs, one entry per connected video. The files go to ComfyUI's temp folder."""
    import folder_paths
    sub = "h3_timeline"
    folder = os.path.join(folder_paths.get_temp_directory(), sub)
    os.makedirs(folder, exist_ok=True)
    out = []
    for k, video in sorted(videos.items()):
        audio = audios.get(k)
        if audio is not None and audio["waveform"].shape[-1] == 0:
            audio = None
        name = "{}_{}".format(uuid.uuid4().hex, k)
        write_proxy(os.path.join(folder, name + ".mp4"), video, audio)
        thumbs = write_thumbs(os.path.join(folder, name + ".jpg"), video)
        out.append({"src": k, "frames": int(video.shape[0]), "subfolder": sub, "proxy": name + ".mp4",
                    "sheet": name + ".jpg", "thumbs": thumbs,
                    "peaks": peaks(audio, video.shape[0]) if audio is not None else None})
    return out
