"""Extend a video: put existing clips (and their audio) into a MiniMax H3 latent as frozen frames — at the start
(extend after), at the end (extend before) or anywhere in between — and generate everything around them.

Each clip is encoded with the video VAE (its audio with the audio VAE) and written into the latent tokens at its
position; the latent's noise mask is 0 there and 1 everywhere else. Every sampler keeps masked-out tokens exactly as
they are (H3 gives them a clean timestep), so the clips are not regenerated and the rest of the video is made around
them. This is the same "prefix" hand-off the window engine uses between windows, starting from your own footage.

H3's latent time grid: every 17 frames are one 1-frame latent + four 4-frame latents. A clip starts on a block (frame
0, 17, 34...) and fills whole latents: it is 1 frame, 17k frames (whole blocks) or 17k+5 frames (whole blocks + the
1+4-frame start of the next one). A clip at the end of the video is 17k+5, as the video itself is.
"""

import logging

import torch

import comfy.nested_tensor
import comfy.utils

from .h3_windows import FPS, audio_ticks, frames_for_tokens, frozen_frames, tokens_for_frames  # noqa: F401

POSITIONS = ("start (extend after)", "end (extend before)", "custom")
MAX_EXTRA_CLIPS = 8


def snap_frames(n, plus5_only=False):
    """The longest clip length <= n that fills whole latents from a block start: 1, 17k or 17k+5 (17k+5 or 1 only
    with plus5_only, for a clip that must end with the video)."""
    if n < 1:
        return 0
    best = 1
    if n >= 5:
        best = n - (n - 5) % 17                     # 17k+5
    if not plus5_only and n >= 17:
        best = max(best, n - n % 17)                # 17k
    return best


def clip_tokens(n):
    """Latent frames of a clip of n frames (from snap_frames): 1 for a single frame, 5k for 17k, 5k+2 for 17k+5."""
    if n == 1:
        return 1
    if n % 17 == 0:
        return n // 17 * 5
    return tokens_for_frames(n)


def clip_position(position, frame_idx, n, latent_t, name="the clip"):
    """First frame of the clip in the latent: start = 0, end = the last block start it fits from (exactly the end
    for a 17k+5 clip), custom = frame_idx (a multiple of 17; anything else is rounded to the nearest one)."""
    total = frames_for_tokens(latent_t)
    tk = clip_tokens(n)
    last = ((latent_t - tk) // 5) * 5          # the last block start the clip fits from, in latent frames
    if position.startswith("start"):
        return 0
    if position.startswith("end"):
        return frames_for_tokens(last)
    f0 = int(round(max(frame_idx, 0) / 17.0)) * 17
    if f0 // 17 * 5 > last:
        raise ValueError("Minimax H3 Extend Video: with frame_idx {} {} ({} frames) would run past the end of the "
                         "{}-frame video. The latest start that fits is {} (or choose position = end).".format(
                             frame_idx, name, n, total, frames_for_tokens(last)))
    if f0 != frame_idx:
        logging.warning("Minimax H3 Extend Video: frame_idx {} of {} is not on H3's 17-frame grid; it starts at {}."
                        .format(frame_idx, name, f0))
    return f0


def clip_from_latent(clip_latent, lat_v):
    """(video latent, audio latent or None) of an H3 latent given as the clip (e.g. a video H3 made), on the target's
    latent grid."""
    cs = clip_latent["samples"]
    if getattr(cs, "is_nested", False):
        cv = cs.tensors[0]
        ca = cs.tensors[1] if len(cs.tensors) > 1 else None
    else:
        cv, ca = cs, None
    if cv.ndim != 5:
        raise ValueError("Minimax H3 Extend Video: clip_latent must be a MiniMax H3 video latent.")
    if tuple(cv.shape[3:]) != tuple(lat_v.shape[3:]) or cv.shape[1] != lat_v.shape[1]:
        raise ValueError("Minimax H3 Extend Video: clip_latent is {}x{} but the video is {}x{} (in pixels). A latent "
                         "cannot be resized: generate at the same size, or connect the decoded frames to video instead."
                         .format(cv.shape[4] * 16, cv.shape[3] * 16, lat_v.shape[4] * 16, lat_v.shape[3] * 16))
    return cv, ca


def latent_clip_tokens(t, plus5_only=False):
    """The longest token count <= t a clip latent can be cut to: 1, 5k or 5k+2."""
    best = 1 if t >= 1 else 0
    if t >= 2:
        best = t - (t - 2) % 5
    if not plus5_only and t >= 5:
        best = max(best, t - t % 5)
    return best


def encode_clip(vae, frames, n):
    """VAE latents of an n-frame clip (n from snap_frames). H3's VAE encodes 17k+5 frames (5k+2 latents), dropping its
    last 3 latents; a 17k clip is padded with 5 copies of its last frame and cut back to its own 5k latents (each
    17-frame block is encoded on its own, so those are exact)."""
    if n > 1 and n % 17 == 0:
        pad = frames[-1:].expand(5, -1, -1, -1)
        return vae.encode(torch.cat([frames, pad], 0))[:, :, :n // 17 * 5]
    return vae.encode(frames)


def freeze_clips(latent, vae, clips, audio_vae=None):
    """Freeze several clips in one latent. clips: [{"name", "video" or "latent", "audio", "position", "frame_idx"}].
    Returns (latent, [(name, first frame, frames used)])."""
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5:
        raise ValueError("Minimax H3 Extend Video needs a MiniMax H3 audio+video latent (from Image to Video, "
                         "Reference to Video or Empty MiniMax H3 AV Latent).")
    lat_v, lat_a = samples.tensors[0], samples.tensors[1]
    latent_t = lat_v.shape[2]
    total = frames_for_tokens(latent_t)
    height, width = lat_v.shape[3] * 16, lat_v.shape[4] * 16
    out_v, out_a = lat_v.clone(), lat_a.clone()
    mask_v = torch.ones((1, 1) + tuple(lat_v.shape[2:]), dtype=torch.float32, device=lat_v.device)
    mask_a = torch.ones((1, 1) + tuple(lat_a.shape[2:]), dtype=torch.float32, device=lat_a.device)
    placed, notes = [], []
    for c in clips:
        name, position, at_end = c["name"], c["position"], c["position"].startswith("end")
        if c.get("latent") is not None:
            cv, ca = clip_from_latent(c["latent"], lat_v)
            if c.get("video") is not None:
                logging.info("Minimax H3 Extend Video: clip_latent is connected, so video is not used.")
            have = frames_for_tokens(cv.shape[2])
            tk = latent_clip_tokens(cv.shape[2], at_end)
            n = 1 if tk == 1 else (tk // 5 * 17 if tk % 5 == 0 else frames_for_tokens(tk))
        else:
            have = c["video"].shape[0]
            n = snap_frames(have, at_end)
            tk = clip_tokens(n)
        if n < 1:
            raise ValueError("Minimax H3 Extend Video: {} has no frames.".format(name))
        if n >= total:
            raise ValueError("Minimax H3 Extend Video: {} ({} frames used of {}) fills the whole {}-frame video, so "
                             "there is nothing left to generate. Set the length to the clips plus the extension "
                             "(e.g. {} frames for 10 s more).".format(name, n, have, total, n + 240))
        f0 = clip_position(position, c.get("frame_idx", 0), n, latent_t, name)
        t0, f1 = f0 // 17 * 5, f0 + n
        # a clip longer than its usable length keeps the side that meets the generated part (the seam stays your
        # footage) and drops the far side, which you put back from the original in the edit: at the start (extend
        # after) it keeps its end; at the end (extend before) or at a custom frame it keeps its start
        keep_end = position.startswith("start")
        if c.get("latent") is not None:
            skip_tok = (cv.shape[2] - tk) // 5 * 5 if keep_end else 0
            skip = frames_for_tokens(skip_tok)
            z = cv[:, :, skip_tok:skip_tok + tk]
        else:
            skip = have - n if keep_end else 0
            frames = c["video"][skip:skip + n, :, :, :3]
            if frames.shape[1] != height or frames.shape[2] != width:
                frames = comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "lanczos",
                                                    "center").movedim(1, -1)
            z = encode_clip(vae, frames, n)
        if z.shape[2] < tk:
            raise ValueError("Minimax H3 Extend Video: {} gave {} latent frames for {} video frames, expected {}."
                             .format(name, z.shape[2], n, tk))
        for other, o0, o1 in placed:
            if f0 < o1 and o0 < f1:
                raise ValueError("Minimax H3 Extend Video: {} (frames {}-{}) overlaps {} (frames {}-{}). Move one of "
                                 "them with its position / frame_idx.".format(name, f0, f1 - 1, other, o0, o1 - 1))
        placed.append((name, f0, f1))
        out_v[:, :, t0:t0 + tk] = z[:, :, :tk].to(device=out_v.device, dtype=out_v.dtype)
        mask_v[:, :, t0:t0 + tk] = 0.0

        za = None
        if c.get("latent") is not None and ca is not None:
            za = ca
            if c.get("audio") is not None:
                logging.info("Minimax H3 Extend Video: the audio inside clip_latent is used; the audio input is not.")
        elif c.get("audio") is not None:
            if audio_vae is None:
                raise ValueError("Minimax H3 Extend Video: connect audio_vae to freeze the clips' audio.")
            from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
            za, _ = _encode_ref_audio(audio_vae, c["audio"])
        audio_note = "no audio (generated)"
        if za is not None:
            za = za[..., audio_ticks(skip):]
            a0 = min(audio_ticks(f0), lat_a.shape[-1])
            ticks = max(0, min(audio_ticks(f1) - a0, za.shape[-1], lat_a.shape[-1] - a0))
            out_a[..., a0:a0 + ticks] = za[..., :ticks].to(device=out_a.device, dtype=out_a.dtype)
            mask_a[..., a0:a0 + ticks] = 0.0
            audio_note = "audio frozen for {:.2f} s{}".format(
                ticks / audio_ticks(FPS), " (shorter than the clip)" if ticks < audio_ticks(f1) - a0 - 1 else "")
        trim = "" if n == have else "; its frames {}-{} used, put frames {} back from the original in the edit".format(
            skip, skip + n - 1, "0-{}".format(skip - 1) if skip else "{}-{}".format(n, have - 1))
        notes.append("{}: frames {}-{} ({:.2f}-{:.2f} s), {} of its {} frames{}, {}".format(
            name, f0, f1 - 1, f0 / FPS, f1 / FPS, n, have, trim, audio_note))

    spans = sorted((o0, o1) for _, o0, o1 in placed)
    gen, cur = [], 0
    for o0, o1 in spans:
        if o0 > cur:
            gen.append((cur, o0))
        cur = max(cur, o1)
    if cur < total:
        gen.append((cur, total))
    for g0, g1 in gen:
        if 0 < g0 and g1 < total and g1 - g0 < 17:
            logging.warning("Minimax H3 Extend Video: only {} frames ({}-{}) are generated between two clips; the model "
                            "has very little room to join them.".format(g1 - g0, g0, g1 - 1))
    if latent.get("noise_mask") is not None:
        logging.warning("Minimax H3 Extend Video: the latent already had a noise mask; it is replaced.")
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((out_v, out_a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((mask_v, mask_a))
    logging.info("Minimax H3 Extend Video ({} frames): {}; frames {} are generated.".format(
        total, "; ".join(notes), " and ".join("{}-{}".format(a, b - 1) for a, b in gen) or "none"))
    return out, [(nm, a, b - a) for nm, a, b in placed]


def freeze_clip(latent, vae, video=None, audio=None, audio_vae=None, position=POSITIONS[0], frame_idx=0,
                clip_latent=None):
    """One clip: (latent with the clip frozen at its position, frozen frame count, first frame of the clip)."""
    if video is None and clip_latent is None:
        raise ValueError("Minimax H3 Extend Video: connect the clip to video (frames) or clip_latent (an H3 latent).")
    out, placed = freeze_clips(latent, vae, [{"name": "the clip", "video": video, "latent": clip_latent,
                                               "audio": audio, "position": position, "frame_idx": frame_idx}], audio_vae)
    return out, placed[0][2], placed[0][1]


def freeze_prefix(latent, vae, video, audio=None, audio_vae=None):
    """The clip at the start (1.8.0 behaviour): (latent, frozen frame count)."""
    out, n, _ = freeze_clip(latent, vae, video, audio, audio_vae)
    return out, n
