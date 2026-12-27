"""Look lock for the Long Generation node: each later window's colour and brightness are pulled back to the first
window of its shot, the only one made before any drift.

A finished window is compared with the reference on a coarse grid of time averages, so what is measured is the look
of the picture and not its movement. The shift per latent channel is the median over the grid cells: someone who moved
or turned changes some cells, a drift in light or colour changes all of them. The shift is taken off the window before
the next one carries on from it, so drift is not handed on. Only the video latents are touched.

It is meant for a shot whose framing stays about the same, so it does less, down to nothing, when
  * the picture is laid out differently from the reference (another framing, another shot): no fair comparison;
  * the shift within one window is large: a light switched on, not drift."""

import math

import torch
import torch.nn.functional as F

CLIP_TOKENS = 5
GRID = 12                       # cells across and down
RAMP = 4                        # new latent frames over which the correction comes in after frozen frames
# Measured on H3 videos in latent units: the same shot at two moments 0.90 alike, 0.10-0.15 apart; another shot of the
# same scene below 0.30 alike; 4% more brightness 0.21 apart, lights down to half 0.37.
ALIKE = (0.60, 0.85)            # layout similarity: nothing below the first, full strength from the second
SHIFT = (0.25, 0.35)            # size of the shift (rms over the channels): full strength up to the first, nothing from the second


def look(video, start):
    """{phase: [C, GRID, GRID]}: time averages, one per position in H3's 5-latent blocks. A block's first latent is a
    still of its own with other statistics than the four after it, so like is compared with like."""
    out = {}
    for i in range(min(CLIP_TOKENS, video.shape[2])):
        frames = video[:, :, i::CLIP_TOKENS].float()
        out[(start + i) % CLIP_TOKENS] = F.adaptive_avg_pool2d(frames.mean(dim=(0, 2)), GRID)
    return out


def reference(video, start):
    """The look of a shot's first window. Its last 17 frames, softer in H3, are left out when enough remains."""
    keep = video.shape[2] - CLIP_TOKENS
    return look(video[:, :, :keep] if keep >= CLIP_TOKENS else video, start)


def measure(ref, new):
    """(shift per channel, layout similarity -1..1) of one look against the reference."""
    phases = [p for p in new if p in ref]
    a, b = torch.stack([ref[p] for p in phases]), torch.stack([new[p] for p in phases])   # [phase, C, GRID, GRID]
    shift = (b - a).movedim(1, 0).flatten(1).median(dim=1).values
    a, b = a - a.mean(dim=(2, 3), keepdim=True), b - b.mean(dim=(2, 3), keepdim=True)
    return shift, float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-6))


def strength(shift, alike):
    """(0..1, why it is not 1)"""
    size = float(shift.pow(2).mean().sqrt())
    by_layout = min(1.0, max(0.0, (alike - ALIKE[0]) / (ALIKE[1] - ALIKE[0])))
    by_size = min(1.0, max(0.0, (SHIFT[1] - size) / (SHIFT[1] - SHIFT[0])))
    if by_layout < 1 and by_layout <= by_size:
        return by_layout * by_size, "the framing differs from the shot's first window"
    return by_layout * by_size, "the light or colour changed too much to be drift" if by_size < 1 else ""


def lock(win, t0, held, ref, prefix):
    """The window [B, C, T, H, W] with its look pulled back to ref, and a line for the console.

    held: how many latent frames at its start are shared with the window before; only the new ones are measured.
    prefix: the shared ones are frozen, so they stay as they are and the correction comes in over the next few.
    Otherwise all are corrected and the crossfade over the shared ones brings it in."""
    if held >= win.shape[2]:
        return win, "nothing new to correct"
    new = look(win[:, :, held:], t0 + held)
    if not any(p in ref for p in new):
        return win, "left alone (too short to compare)"
    shift, alike = measure(ref, new)
    s, why = strength(shift, alike)
    numbers = "similarity {:.2f}, shift {:.3f}".format(alike, float(shift.pow(2).mean().sqrt()))
    if s <= 0:
        return win, "left alone: {} ({})".format(why, numbers)
    ramp = torch.ones(win.shape[2])
    if prefix and held > 0:
        ramp[:held] = 0.0
        for i in range(min(RAMP, win.shape[2] - held)):
            ramp[held + i] = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / (RAMP + 1))
    win = win - (s * shift).view(1, -1, 1, 1, 1) * ramp.view(1, 1, -1, 1, 1)
    return win, "corrected at {:.0%}{} ({})".format(s, ", as " + why if s < 0.95 else "", numbers)
