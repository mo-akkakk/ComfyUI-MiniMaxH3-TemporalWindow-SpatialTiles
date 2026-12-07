"""Extend a video: put an existing clip (and its audio) into the start of a MiniMax H3 latent as frozen frames.

The clip is encoded with the video VAE (its audio with the audio VAE) and written into the first latent tokens;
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


def freeze_prefix(latent, vae, video, audio=None, audio_vae=None):
    """(latent with the clip frozen at its start, frozen frame count)."""
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5:
        raise ValueError("Minimax H3 Extend Video needs a MiniMax H3 audio+video latent (from Image to Video, "
                         "Reference to Video or Empty MiniMax H3 AV Latent).")
    lat_v, lat_a = samples.tensors[0], samples.tensors[1]
    total = frames_for_tokens(lat_v.shape[2])
    n = snap_frames(video.shape[0])
    if n < 1:
        raise ValueError("Minimax H3 Extend Video: the video has no frames.")
    if n >= total:
        raise ValueError("Minimax H3 Extend Video: the clip ({} frames used of {}) fills the whole {}-frame latent, so "
                         "there is nothing left to generate. Set the length to the clip plus the extension "
                         "(e.g. {} frames for 10 s more).".format(n, video.shape[0], total, n + 240))
    if audio is not None and audio_vae is None:
        raise ValueError("Minimax H3 Extend Video: connect audio_vae to freeze the clip's audio.")

    height, width = lat_v.shape[3] * 16, lat_v.shape[4] * 16
    frames = video[:n, :, :, :3]
    if frames.shape[1] != height or frames.shape[2] != width:
        frames = comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
    z = vae.encode(frames)
    tk = tokens_for_frames(n)
    if z.shape[2] < tk:
        raise ValueError("Minimax H3 Extend Video: the VAE gave {} latent frames for {} video frames, expected {}."
                         .format(z.shape[2], n, tk))
    out_v = lat_v.clone()
    out_v[:, :, :tk] = z[:, :, :tk].to(device=out_v.device, dtype=out_v.dtype)
    mask_v = torch.ones((1, 1) + tuple(lat_v.shape[2:]), dtype=torch.float32, device=lat_v.device)
    mask_v[:, :, :tk] = 0.0

    out_a = lat_a.clone()
    mask_a = torch.ones((1, 1) + tuple(lat_a.shape[2:]), dtype=torch.float32, device=lat_a.device)
    audio_note = "audio is generated for the whole video"
    if audio is not None:
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
        za, _ = _encode_ref_audio(audio_vae, audio)
        ticks = min(audio_ticks(n), za.shape[-1], lat_a.shape[-1])
        out_a[..., :ticks] = za[..., :ticks].to(device=out_a.device, dtype=out_a.dtype)
        mask_a[..., :ticks] = 0.0
        audio_note = "its audio frozen for {:.2f} s".format(ticks / (audio_ticks(FPS)))
        if ticks < audio_ticks(n) - 1:
            audio_note += " (the audio is shorter than the clip)"

    if latent.get("noise_mask") is not None:
        logging.warning("Minimax H3 Extend Video: the latent already had a noise mask; it is replaced.")
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((out_v, out_a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((mask_v, mask_a))
    logging.info("Minimax H3 Extend Video: frames 0-{} ({:.2f} s) of {} frozen from the clip ({} of its {} frames, on "
                 "H3's 17k+5 grid), {}; frames {}-{} are generated.".format(
                     n - 1, n / FPS, total, n, video.shape[0], audio_note, n, total - 1))
    return out, n
