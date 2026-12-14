"""Extend a video: put an existing clip (and its audio) into a MiniMax H3 latent as frozen frames — at the start
(extend after), at the end (extend before) or anywhere in between.

The clip is encoded with the video VAE (its audio with the audio VAE) and written into the latent tokens at its position;
the latent's noise mask is 0 there and 1 everywhere else. Every sampler keeps masked-out tokens exactly as they
are (H3 gives them a clean timestep), so the clip is not regenerated and the rest of the video continues from it.
This is the same "prefix" hand-off the window engine uses between windows, starting from your own footage.
"""

import logging

import torch

import comfy.nested_tensor
import comfy.utils

from .h3_windows import FPS, audio_ticks, frames_for_tokens, frozen_frames, tokens_for_frames  # noqa: F401


def snap_frames(n):
    """Frames of a clip that fill whole latent tokens from the start: 1, or 17k+5 (H3's clip grid), rounded down."""
    if n < 5:
        return 1 if n >= 1 else 0
    return n - (n - 5) % 17


def clip_tokens(n):
    """Latent frames of a clip of n frames (n from snap_frames): 1 for a single frame, else 5k+2."""
    return 1 if n == 1 else tokens_for_frames(n)


POSITIONS = ("start (extend after)", "end (extend before)", "custom")


def clip_position(position, frame_idx, n, latent_t):
    """First frame of the clip in the latent. Clips start on H3's 17-frame block grid, so the clip's own first latent
    frame (a single-image one) lands where the latent has one: start = 0, end = total - clip (always a block start when
    both are 17k+5), custom = frame_idx (a multiple of 17; anything else is rounded to the nearest one)."""
    total = frames_for_tokens(latent_t)
    tk = clip_tokens(n)
    last = ((latent_t - tk) // 5) * 5          # the last block start the clip fits from, in latent frames
    if position.startswith("start"):
        return 0
    if position.startswith("end"):
        return frames_for_tokens(last)
    f0 = int(round(max(frame_idx, 0) / 17.0)) * 17
    if f0 // 17 * 5 > last:
        raise ValueError("Minimax H3 Extend Video: with frame_idx {} the {}-frame clip would run past the end of the "
                         "{}-frame video. The latest start that fits is {} (or choose position = end).".format(
                             frame_idx, n, total, frames_for_tokens(last)))
    if f0 != frame_idx:
        logging.warning("Minimax H3 Extend Video: frame_idx {} is not on H3's 17-frame grid; the clip starts at {}."
                        .format(frame_idx, f0))
    return f0


def clip_from_latent(clip_latent, lat_v):
    """(video latent, audio latent or None, frames) of an H3 latent given as the clip (e.g. a video H3 made), on the
    target's latent grid."""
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
    return cv, ca, frames_for_tokens(cv.shape[2])


def freeze_clip(latent, vae, video=None, audio=None, audio_vae=None, position=POSITIONS[0], frame_idx=0,
                clip_latent=None):
    """(latent with the clip frozen at its position, frozen frame count, first frame of the clip).
    The clip is `video` (frames, encoded here) or `clip_latent` (an H3 latent, used as it is: no VAE round trip)."""
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5:
        raise ValueError("Minimax H3 Extend Video needs a MiniMax H3 audio+video latent (from Image to Video, "
                         "Reference to Video or Empty MiniMax H3 AV Latent).")
    if video is None and clip_latent is None:
        raise ValueError("Minimax H3 Extend Video: connect the clip to video (frames) or clip_latent (an H3 latent).")
    lat_v, lat_a = samples.tensors[0], samples.tensors[1]
    latent_t = lat_v.shape[2]
    total = frames_for_tokens(latent_t)
    from_latent = clip_latent is not None
    if from_latent:
        cv, ca, clip_len = clip_from_latent(clip_latent, lat_v)
        if video is not None:
            logging.info("Minimax H3 Extend Video: clip_latent is connected, so video is not used.")
    else:
        clip_len = video.shape[0]
    n = snap_frames(clip_len)
    if n < 1:
        raise ValueError("Minimax H3 Extend Video: the clip has no frames.")
    if n >= total:
        raise ValueError("Minimax H3 Extend Video: the clip ({} frames used of {}) fills the whole {}-frame latent, so "
                         "there is nothing left to generate. Set the length to the clip plus the extension "
                         "(e.g. {} frames for 10 s more).".format(n, clip_len, total, n + 240))
    if audio is not None and audio_vae is None and not (from_latent and ca is not None):
        raise ValueError("Minimax H3 Extend Video: connect audio_vae to freeze the clip's audio.")
    f0 = clip_position(position, frame_idx, n, latent_t)
    t0, tk = f0 // 17 * 5, clip_tokens(n)  # f0 is a block start: 17 frames = 5 latent frames
    f1 = f0 + n

    # a clip longer than its 17k+5 part keeps the side that meets the generated part (the seam stays your footage)
    # and drops the far side, which you put back from the original in the edit: at the start (extend after) it keeps
    # its end and drops its first frames; at the end (extend before) or at a custom frame it keeps its start
    if from_latent:
        # whole 17-frame blocks only, so the kept part still starts with a single-frame latent
        skip_tok = (cv.shape[2] - tk) // 5 * 5 if position.startswith("start") else 0
        skip = frames_for_tokens(skip_tok)
        z = cv[:, :, skip_tok:skip_tok + tk]
    else:
        height, width = lat_v.shape[3] * 16, lat_v.shape[4] * 16
        skip = clip_len - n if position.startswith("start") else 0
        frames = video[skip:skip + n, :, :, :3]
        if frames.shape[1] != height or frames.shape[2] != width:
            frames = comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
        z = vae.encode(frames)
    if z.shape[2] < tk:
        raise ValueError("Minimax H3 Extend Video: the clip gave {} latent frames for {} video frames, expected {}."
                         .format(z.shape[2], n, tk))
    out_v = lat_v.clone()
    out_v[:, :, t0:t0 + tk] = z[:, :, :tk].to(device=out_v.device, dtype=out_v.dtype)
    mask_v = torch.ones((1, 1) + tuple(lat_v.shape[2:]), dtype=torch.float32, device=lat_v.device)
    mask_v[:, :, t0:t0 + tk] = 0.0

    out_a = lat_a.clone()
    mask_a = torch.ones((1, 1) + tuple(lat_a.shape[2:]), dtype=torch.float32, device=lat_a.device)
    audio_note = "audio is generated for the whole video"
    za = None
    if from_latent and ca is not None:
        za = ca
        if audio is not None:
            logging.info("Minimax H3 Extend Video: the audio inside clip_latent is used; the audio input is not.")
    elif audio is not None:
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
        za, _ = _encode_ref_audio(audio_vae, audio)
    if za is not None:
        za = za[..., audio_ticks(skip):]
        a0 = min(audio_ticks(f0), lat_a.shape[-1])
        ticks = max(0, min(audio_ticks(f1) - a0, za.shape[-1], lat_a.shape[-1] - a0))
        out_a[..., a0:a0 + ticks] = za[..., :ticks].to(device=out_a.device, dtype=out_a.dtype)
        mask_a[..., a0:a0 + ticks] = 0.0
        audio_note = "its audio frozen for {:.2f} s".format(ticks / audio_ticks(FPS))
        if ticks < audio_ticks(f1) - a0 - 1:
            audio_note += " (the audio is shorter than the clip)"

    if latent.get("noise_mask") is not None:
        logging.warning("Minimax H3 Extend Video: the latent already had a noise mask; it is replaced.")
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((out_v, out_a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((mask_v, mask_a))
    gen = []
    if f0 > 0:
        gen.append("{}-{}".format(0, f0 - 1))
    if f1 < total:
        gen.append("{}-{}".format(f1, total - 1))
    logging.info("Minimax H3 Extend Video: frames {}-{} ({:.2f}-{:.2f} s) of {} frozen from the clip{} ({} of its {} "
                 "frames, on H3's 17k+5 grid{}), {}; frames {} are generated.".format(
                     f0, f1 - 1, f0 / FPS, f1 / FPS, total, " latent (no VAE round trip)" if from_latent else "",
                     n, clip_len,
                     "" if n == clip_len else ": its frames {}-{}; put frames {} back from the original in the edit".format(
                         skip, skip + n - 1, "0-{}".format(skip - 1) if skip else "{}-{}".format(n, clip_len - 1)),
                     audio_note, " and ".join(gen)))
    return out, n, f0


def freeze_prefix(latent, vae, video, audio=None, audio_vae=None):
    """The clip at the start (1.8.0 behaviour): (latent, frozen frame count)."""
    out, n, _ = freeze_clip(latent, vae, video, audio, audio_vae)
    return out, n
