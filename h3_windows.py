"""Minimax H3 V2V Temporal Window & Spatial Tiles (mo-akkakk): temporal windows (stage 1 + 2) and spatial tiles (stage 2), as one model patch.

The patch wraps the guider's sampling run (OUTER_SAMPLE), so it works with KSampler,
SamplerCustomAdvanced and any guider, and every piece is an ordinary native H3 run:

  * windows are sampled one after another over the connected sigmas;
  * window k gets window k-1's finished frames over their overlap (video + audio)
    as a frame-0 guide clip, the latent form of "Add Guide with the previous batch's
    last frames", and the overlap is crossfaded ease-in-out;
  * each window's conditioning is the native one, re-timed to the window: reference
    videos sliced to the window, frame guides moved to window time (and dropped from
    windows that don't contain them);
  * with the CLIP routed through the node, the prompt is re-encoded per window, so Qwen
    sees only that window of <Video N> with timestamps from 0 (like a manual batch),
    and per tile with the matching crop;
  * optional spatial tiles inside a window, each sampled on its own crop and feather-blended;
    the soundtrack is taken from the first tile (or kept from the input);
  * optional colour match: a small per-channel DC offset (median, clamped) between a tile
    and its neighbours, and between a window and the previous window over their overlap.

Ideas for the guide resize and colour match come from LBH-123-AI's MMH3 Split Upscale; cropping guide clips at 5-latent chunks comes from the
native MiniMaxH3ContextWindows support in ComfyUI.
"""

import logging
import math
import re

import torch

import comfy.model_management
import comfy.patcher_extension
import comfy.sampler_helpers
import comfy.samplers
import comfy.utils
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE

from . import h3_look, h3_memory
from .h3_guides import current_step

WRAPPER_KEY = "minimax_h3_windows"
TEXT_SOURCE = "minimax_h3_text_source"
CLIP_TOKENS = 5
FPS = 24
COLOR_CLAMP = 0.05
KEYSTONE_KEEP = 2       # strong keystone: how many of the carried latents (8 frames) before the join are shown as they are


def frames_for_tokens(t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(t))


def tokens_for_frames(frames):
    """Latent length of the largest valid H3 clip (17k + 5 frames) that fits in `frames`."""
    return 2 + 5 * max(0, (frames - 5) // 17)


def audio_ticks(frames):
    return round(frames * FRAME_RESCALE)


def frozen_frames(mask_v):
    """Frames at the start of the video whose latent tokens are all frozen (noise mask 0), e.g. a clip put there
    by Minimax H3 Extend Video. mask_v: the video noise mask [B, C, T, H, W]."""
    t = 0
    while t < mask_v.shape[2] and float(mask_v[:, :, t].max()) == 0.0:
        t += 1
    return frames_for_tokens(t)


def kept_gap(mask_v):
    """(kept, end): the frames kept at the start of the video (frozen_frames), and where the part to make after them
    ends: at the next kept clip, else at the end of the video."""
    kept, t = frozen_frames(mask_v), 0
    while t < mask_v.shape[2] and frames_for_tokens(t) < kept:
        t += 1
    while t < mask_v.shape[2] and float(mask_v[:, :, t].max()) > 0.0:
        t += 1
    return kept, frames_for_tokens(t)


def memory_note():
    """GPU memory after a window, for the log: a run that slows down window after window shows here."""
    try:
        if not torch.cuda.is_available():
            return ""
        dev = comfy.model_management.get_torch_device()
        free = comfy.model_management.get_free_memory(dev) / 2 ** 30
        return "; GPU memory: {:.1f} GB allocated, {:.1f} GB reserved, {:.1f} GB free".format(
            torch.cuda.memory_allocated(dev) / 2 ** 30, torch.cuda.memory_reserved(dev) / 2 ** 30, free)
    except Exception:
        return ""


def plan_windows(latent_t, window_frames, overlap_frames, min_final_frames=0, skip_tokens=0):
    """[(start, length)] in latent tokens, clip-aligned.

    The last window ends on the last frame. By default it is pulled back to the full window
    length. With min_final_frames > 0 it keeps its natural (shorter) length when that is at
    least min_final_frames, and is otherwise pulled back only far enough to reach that minimum.
    skip_tokens: the last skip_tokens of each window are not kept (the next window remakes them), so the next
    window starts that much earlier and carries the frames before them.
    """
    win = tokens_for_frames(window_frames)
    if window_frames <= 0 or win >= latent_t:
        return [(0, latent_t)]
    if skip_tokens <= 0 or win - 2 * CLIP_TOKENS < skip_tokens:
        skip_tokens = 0                     # windows too short to drop a block from
    ov = min(tokens_for_frames(overlap_frames), win - CLIP_TOKENS - skip_tokens)
    min_tok = min(win, tokens_for_frames(min_final_frames)) if min_final_frames > 0 else win
    windows = [(0, win)]
    while windows[-1][0] + win < latent_t:
        start = windows[-1][0] + win - ov - skip_tokens
        if start + win > latent_t and latent_t - start < min_tok:
            start = (latent_t - min_tok) // CLIP_TOKENS * CLIP_TOKENS
        windows.append((start, min(win, latent_t - start)))
    return windows


def plan_tiles(total, size, overlap):
    """[(start, stop)] in latent units covering [0, total), starts on the 2x2 patch grid."""
    if size <= 0 or size >= total:
        return [(0, total)]
    stride = max(2, size - overlap)
    n = max(2, math.ceil((total - size) / stride) + 1)
    last = (total - size) // 2 * 2
    starts = sorted({min(last, round(i * last / (n - 1) / 2) * 2) for i in range(n)})
    spans = [(s, s + size) for s in starts]
    spans[-1] = (spans[-1][0], total)
    return spans


def plan_tiles_count(total, count, overlap):
    """Exactly `count` tiles (fewer only if the frame is too small) covering [0, total), starts on the 2x2 patch
    grid, neighbours sharing at least `overlap` latents. Tiles are as small as that allows, all the same size."""
    count = max(1, int(count))
    if count == 1 or total <= 2:
        return [(0, total)]
    count = min(count, total // 2)
    size = min(total, math.ceil((total + (count - 1) * overlap) / count))
    size += size % 2
    while size < total:
        d = (total - size) // 2                     # free range, in 2-latent steps
        if d < count - 1:                           # not enough room for distinct starts: fewer tiles
            count = d + 1
        gap = 2 * math.ceil(d / (count - 1)) if count > 1 else 0
        if gap <= size - overlap:
            break
        size += 2
    if size >= total or count == 1:
        return [(0, total)]
    d = (total - size) // 2
    starts = [2 * round(i * d / (count - 1)) for i in range(count)]
    spans = [(st, st + size) for st in starts]
    spans[-1] = (spans[-1][0], total)
    return spans


def feather(n, left, right):
    w = torch.ones(n)
    i = torch.arange(n, dtype=torch.float32)
    if left > 0:
        w = torch.minimum(w, (i + 1.0) / (left + 1.0))
    if right > 0:
        w = torch.minimum(w, (n - i) / (right + 1.0))
    return w


def ease_in_out(n):
    t = torch.linspace(0.0, 1.0, n + 2)[1:-1]
    return t * t * (3.0 - 2.0 * t)


def tile_weight(ys, xs, yi, xi):
    (y0, y1), (x0, x1) = ys[yi], xs[xi]
    wy = feather(y1 - y0, ys[yi - 1][1] - y0 if yi > 0 else 0, y1 - ys[yi + 1][0] if yi + 1 < len(ys) else 0)
    wx = feather(x1 - x0, xs[xi - 1][1] - x0 if xi > 0 else 0, x1 - xs[xi + 1][0] if xi + 1 < len(xs) else 0)
    return wy.view(-1, 1) * wx.view(1, -1)


def dc_offset(pairs, clamp=COLOR_CLAMP, min_samples=64):
    """Per-channel median of (new - old) over the given region pairs, clamped; None if there is too little to measure."""
    pairs = [(a, b) for a, b in pairs if a.numel() > 0 and a.numel() // a.shape[1] >= min_samples]
    if not pairs:
        return None
    d = torch.cat([(a.float() - b.float()).movedim(1, -1).reshape(-1, a.shape[1]) for a, b in pairs])
    return d.median(dim=0).values.clamp(-clamp, clamp)


def crop_box(ys, xs, lat_h, lat_w, rh, rw):
    # the tile's normalized frame box on another grid, snapped to the 2x2 patch grid
    ry0 = min(rh - 2, math.floor(ys[0] / lat_h * rh / 2) * 2)
    ry1 = max(ry0 + 2, min(rh, math.ceil(ys[1] / lat_h * rh / 2) * 2))
    rx0 = min(rw - 2, math.floor(xs[0] / lat_w * rw / 2) * 2)
    rx1 = max(rx0 + 2, min(rw, math.ceil(xs[1] / lat_w * rw / 2) * 2))
    return ry0, ry1, rx0, rx1


def exact_crop(lat, ys, xs, lat_h, lat_w):
    """The tile's exact area of a latent on another grid, resampled to an even size.
    On the same grid (stage 1, plate == canvas) this is a plain slice, so nothing changes there."""
    rh, rw = lat.shape[-2], lat.shape[-1]
    fy0, fy1 = ys[0] * rh / lat_h, ys[1] * rh / lat_h
    fx0, fx1 = xs[0] * rw / lat_w, xs[1] * rw / lat_w
    oh = max(2, int(round((fy1 - fy0) / 2)) * 2)
    ow = max(2, int(round((fx1 - fx0) / 2)) * 2)
    if all(abs(v - round(v)) < 1e-6 for v in (fy0, fy1, fx0, fx1)) and round(fy1 - fy0) == oh and round(fx1 - fx0) == ow:
        return lat[..., round(fy0):round(fy1), round(fx0):round(fx1)]
    lead = lat.shape[:-2]
    gy = (fy0 + (torch.arange(oh, dtype=torch.float32) + 0.5) * (fy1 - fy0) / oh) / rh * 2 - 1
    gx = (fx0 + (torch.arange(ow, dtype=torch.float32) + 0.5) * (fx1 - fx0) / ow) / rw * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1).unsqueeze(0).to(lat.device)
    src = lat.reshape(1, -1, rh, rw).float()
    out = torch.nn.functional.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.reshape(tuple(lead) + (oh, ow)).to(lat.dtype)


REF_SHORT_EDGE, REF_MAX_PIXELS = 768, 768 * 1344


def ref_size(w, h):
    """H3's reference-video size for a w x h source (as in MiniMax H3 Reference to Video): 768 short edge,
    768*1344 area cap, multiples of 32, never upscaled."""
    ratio = w / h
    nw, nh = (REF_SHORT_EDGE * ratio, REF_SHORT_EDGE) if ratio >= 1.0 else (REF_SHORT_EDGE, REF_SHORT_EDGE / ratio)
    if nw * nh > REF_MAX_PIXELS:
        k = math.sqrt(REF_MAX_PIXELS / (nw * nh))
        nw, nh = nw * k, nh * k
    cw, ch = max(32, round(nw / 32) * 32), max(32, round(nh / 32) * 32)
    if w * h < cw * ch:
        cw, ch = max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
    return cw, ch


def plate_latent(plate, vae, f_start, f_count, ys, xs, lat_h, lat_w, n_tokens, scale=1.0):
    """Encode the tile's exact area of the full-resolution plate for frames [f_start, f_start + f_count)."""
    frames = plate[f_start:f_start + f_count]
    if frames.shape[0] < f_count:
        return None
    H, W = frames.shape[1], frames.shape[2]
    y0, y1 = round(ys[0] / lat_h * H), round(ys[1] / lat_h * H)
    x0, x1 = round(xs[0] / lat_w * W), round(xs[1] / lat_w * W)
    crop = frames[:, y0:max(y1, y0 + 1), x0:max(x1, x0 + 1), :3]
    # plate_scale: 1.0 = the tile's own size; smaller = fewer reference tokens (faster), still an exact crop
    tw_px = max(32, round((xs[1] - xs[0]) * 16 * scale / 32) * 32)
    th_px = max(32, round((ys[1] - ys[0]) * 16 * scale / 32) * 32)
    cw, ch = ref_size(tw_px, th_px)
    pix = comfy.utils.common_upscale(crop.movedim(-1, 1), cw, ch, "lanczos", "disabled").movedim(1, -1)
    z = vae.encode(pix)
    if z.shape[2] != n_tokens:
        return None
    return z, ch // 16, cw // 16


def crop_pixels(images, ys, xs, lat_h, lat_w):
    h, w = images.shape[1], images.shape[2]
    y0, y1 = round(ys[0] / lat_h * h), max(round(ys[0] / lat_h * h) + 1, round(ys[1] / lat_h * h))
    x0, x1 = round(xs[0] / lat_w * w), max(round(xs[0] / lat_w * w) + 1, round(xs[1] / lat_w * w))
    return images[:, y0:y1, x0:x1]


# ---------------------------------------------------------------- per-piece conditioning


def ref_window_span(ref_t, k0, k1):
    """Latent range of a reference video covering window [k0, k1); a shorter reference gives its tail."""
    if k1 <= ref_t:
        return k0, k1
    return min(k0, (ref_t - 2) // CLIP_TOKENS * CLIP_TOKENS), ref_t


def window_refs(refs, k0, k1):
    out = []
    for blk in refs:
        if blk["kind"] not in ("video", "video_audio"):
            out.append(blk)
            continue
        s, e = ref_window_span(blk["latent_t"], k0, k1)
        new = dict(blk)
        new["latent"] = blk["latent"][:, :, s:e]
        new["latent_t"] = e - s
        audio = blk.get("audio_latent")
        if audio is not None and blk["ref_audio_t"] > 0:
            a0 = min(audio_ticks(frames_for_tokens(s)), audio.shape[-1])
            a1 = min(a0 + audio_ticks(frames_for_tokens(e) - frames_for_tokens(s)), audio.shape[-1])
            if a1 > a0:
                new["audio_latent"] = audio[..., a0:a1]
                new["ref_audio_t"] = a1 - a0
            else:
                new.update({"audio_latent": None, "ref_audio_t": 0, "kind": "video"})
        out.append(new)
    return out


def tile_refs(refs, ys, xs, lat_h, lat_w, crop_images):
    out = []
    for blk in refs:
        if blk["kind"] not in ("video", "video_audio") and not (crop_images and blk["kind"] == "image"):
            out.append(blk)
            continue
        new = dict(blk)
        new["latent"] = exact_crop(blk["latent"], ys, xs, lat_h, lat_w)
        new["latent_h"], new["latent_w"] = new["latent"].shape[-2], new["latent"].shape[-1]
        out.append(new)
    return out


def window_keyframes(keyframes, k0, k1, warned):
    """Frame guides moved to window time. A guide clip that crosses the window edge keeps its 5-latent
    (17-frame) chunks that lie inside the window; its audio is kept as a separate audio guide."""
    f0, frames = frames_for_tokens(k0), frames_for_tokens(k1) - frames_for_tokens(k0)
    a0 = audio_ticks(f0) if k0 > 0 else 0
    a1 = audio_ticks(f0 + frames)
    out = []
    for kf in keyframes:
        idx = kf["resolved_frame_index"] - f0
        latent = kf.get("latent")
        span = 1 if latent is None or latent.shape[2] <= 1 else frames_for_tokens(latent.shape[2])
        if 0 <= idx and idx + span <= frames:
            new = dict(kf)
            new["resolved_frame_index"] = idx
            audio = kf.get("audio_latent")
            if audio is not None:
                max_rt = math.floor(audio_ticks(frames) - FRAME_RESCALE * idx)
                new["audio_latent"] = audio[..., :max_rt] if max_rt >= 1 else None
            out.append(new)
            continue
        if idx >= frames or idx + span <= 0:
            continue
        # crossing the window edge
        if "guide_clip" not in warned:
            warned.add("guide_clip")
            logging.info("MiniMax H3 windows: a guide clip crosses a window edge; the window keeps the part of it inside.")
        if latent is not None and latent.shape[2] > 1:
            vt = latent.shape[2]
            gs = [frames_for_tokens(g) for g in range(vt + 1)]
            chunks = [g for g in range(0, vt, CLIP_TOKENS) if idx + gs[g] >= 0 and idx + gs[min(g + CLIP_TOKENS, vt)] <= frames]
            if chunks:
                new = {k: v for k, v in kf.items() if k != "audio_latent"}
                new["resolved_frame_index"] = idx + gs[chunks[0]]
                new["latent"] = latent[:, :, chunks[0]:chunks[-1] + CLIP_TOKENS]
                out.append(new)
        audio = kf.get("audio_latent")
        if audio is not None:
            t = FRAME_RESCALE * kf["resolved_frame_index"]
            j0, j1 = max(0, math.ceil(a0 - t)), min(audio.shape[-1], math.ceil(a1 - t))
            if j1 > j0:
                new = {k: v for k, v in kf.items() if k != "latent"}
                new["resolved_frame_index"] = (t + j0 - a0) / FRAME_RESCALE
                new["audio_latent"] = audio[..., j0:j1]
                out.append(new)
    return out


def resize_keyframes(keyframes, lat_h, lat_w, warned):
    """Bilinear-resize guide latents encoded at another resolution to the canvas, so tiles crop the right area."""
    out = []
    for kf in keyframes:
        lat = kf.get("latent")
        if lat is not None and tuple(lat.shape[-2:]) != (lat_h, lat_w):
            if "guide_resize" not in warned:
                warned.add("guide_resize")
                logging.info("MiniMax H3 windows: guide latent {}x{} resized to the canvas {}x{}.".format(
                    lat.shape[-1], lat.shape[-2], lat_w, lat_h))
            b, c, t, h, w = lat.shape
            r = torch.nn.functional.interpolate(lat.float().movedim(2, 1).reshape(b * t, c, h, w), size=(lat_h, lat_w),
                                                mode="bilinear", align_corners=False)
            kf = dict(kf)
            kf["latent"] = r.reshape(b, t, c, lat_h, lat_w).movedim(1, 2).to(lat.dtype)
        out.append(kf)
    return out


def tile_keyframes(keyframes, ys, xs):
    out = []
    for kf in keyframes:
        if kf.get("latent") is not None:
            kf = dict(kf)
            kf["latent"] = kf["latent"][..., ys[0]:ys[1], xs[0]:xs[1]]
        out.append(kf)
    return out


def piece_text(source, f0, frames, ys, xs, lat_h, lat_w, crop_images, cache, gen=None, mem=None):
    """Re-encode the prompt for one piece: <Video N> trimmed to the window (timestamps from 0), cropped to the tile.
    With gen (Long Generation node): the window's scheduled prompt text, and Image to Video images only in their window.
    mem (Long Generation memory): earlier stills and voices added after the window's own references."""
    t0, t1 = f0 / FPS, (f0 + frames) / FPS
    text = source["text"]
    if gen is not None:
        text = gen["compose"](source["text"], f0, frames)
    clip = source["clip"]
    if source.get("images") is not None:
        imgs = source["images"]
        at = gen["image_frames"].get(id(source)) if gen is not None else None
        if at is not None and gen["policy"] == "own_window":
            imgs = [im for im, fi in zip(imgs, at) if fi is None or f0 <= fi < f0 + frames]
        if mem is not None and mem.in_text:
            return encode_with_memory(clip, text, [{"type": "image", "data": im} for im in imgs], mem)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, images=imgs))
        return cond[0][0], cond[0][1].get("minimax_token_tags")
    keep = gen["pictures"](f0) if gen is not None and gen.get("pictures") else None
    src_items = source["items"] if keep is None else keep_image_refs(source["items"], set(keep), lambda it: it["type"])
    items = []
    for it in src_items:
        it = dict(it)
        if it["type"] == "video":
            ts = it.get("timestamps") or [i / 2.0 for i in range(it["data"].shape[0])]
            keep = [i for i, t in enumerate(ts) if t0 <= t < t1] or [min(range(len(ts)), key=lambda i: abs(ts[i] - t0))]
            it["data"] = it["data"][keep]
            it["timestamps"] = [ts[i] - ts[keep[0]] for i in keep]
            if ys is not None:
                it["data"] = crop_pixels(it["data"], ys, xs, lat_h, lat_w)
        elif it["type"] == "image" and ys is not None and crop_images:
            it["data"] = crop_pixels(it["data"], ys, xs, lat_h, lat_w)
        items.append(it)
    if mem is not None and mem.in_text:
        return encode_with_memory(clip, text, items, mem)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, minimax_ref_items=items))
    return cond[0][0], cond[0][1].get("minimax_token_tags")


def encode_with_memory(clip, text, items, mem):
    items, first_pic, first_aud = mem.items(items)
    text = h3_memory.add_text(text, h3_memory.memory_text(first_pic, len(mem.pixels), first_aud, [v[0] for v in mem.voices]))
    logging.info("MiniMax H3 Long Generation: prompt with memory:\n{}".format(text))
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, minimax_ref_items=items))
    return cond[0][0], cond[0][1].get("minimax_token_tags")


def plate_refs(orig, refs, k0, k1, ys, xs, lat_h, lat_w, plate, warned, cache):
    """Swap the first reference video's tile latent for the tile's exact area of the full-resolution plate."""
    images, vae, scale = plate
    vi = next((i for i, b in enumerate(orig) if b["kind"] in ("video", "video_audio")), None)
    if vi is None:
        return refs
    s, e = ref_window_span(orig[vi]["latent_t"], k0, k1)
    key = ("plate", s, e, ys, xs)
    if key not in cache:
        f0 = frames_for_tokens(s)
        cache[key] = plate_latent(images, vae, f0, frames_for_tokens(e) - f0, ys, xs, lat_h, lat_w, e - s, scale)
        if cache[key] is None and "plate_short" not in warned:
            warned.add("plate_short")
            logging.warning("MiniMax H3 windows: the plate input is shorter than the reference video; "
                            "those tiles use the reference video instead.")
    hit = cache[key]
    if hit is None:
        return refs
    z, h, w = hit
    refs = list(refs)
    new = dict(refs[vi])
    new["latent"], new["latent_h"], new["latent_w"] = z, h, w
    refs[vi] = new
    return refs


def piece_conds(conds, k0, k1, ys, xs, lat_h, lat_w, crop_images, carry, warned, text_cache, plate=None, gen=None,
                text=True, mem=None):
    out = {}
    split_space = ys is not None
    f0, frames = frames_for_tokens(k0), frames_for_tokens(k1) - frames_for_tokens(k0)
    for kind, lst in conds.items():
        new_lst = []
        for c in lst:
            c = c.copy()
            refs = c.get("minimax_refs")
            keep = gen["pictures"](f0) if gen is not None and gen.get("pictures") and c.get(TEXT_SOURCE) is not None else None
            if refs and keep is not None:
                refs = keep_image_refs(refs, set(keep), lambda b: b.get("kind"))
            if refs:
                orig = refs
                refs = window_refs(refs, k0, k1)
                refs = tile_refs(refs, ys, xs, lat_h, lat_w, crop_images) if split_space else refs
                if split_space and plate is not None:
                    refs = plate_refs(orig, refs, k0, k1, ys, xs, lat_h, lat_w, plate, warned, text_cache)
                c["minimax_refs"] = refs
            c_mem = mem if kind == "positive" else None
            if c_mem is not None:
                c["minimax_refs"] = c_mem.blocks(refs)
            kfs = window_keyframes(c.get("minimax_keyframes") or [], k0, k1, warned)
            if split_space:
                kfs = tile_keyframes(resize_keyframes(kfs, lat_h, lat_w, warned), ys, xs)
            if carry is not None and kind == "positive":
                kfs = kfs + [carry]
            if kfs or "minimax_keyframes" in c:
                c["minimax_keyframes"] = kfs
            source = c.get(TEXT_SOURCE) if text else None
            if source is not None:
                key = (id(source), k0, k1, ys, xs) + (("memory",) if c_mem is not None and c_mem.in_text else ())
                if key not in text_cache:
                    text_cache[key] = piece_text(source, f0, frames, ys, xs, lat_h, lat_w, crop_images, text_cache, gen, c_mem)
                c["cross_attn"], tags = text_cache[key]
                if tags is not None:
                    c["minimax_token_tags"] = tags
            new_lst.append(c)
        out[kind] = new_lst
    return out


# ---------------------------------------------------------------- the sampling wrapper


TIME = r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?"
LINE_START = re.compile(r"^" + TIME + r"\s*[:\-]\s*(.*)$", re.IGNORECASE)              # "6s: text"
LINE_RANGE = re.compile(r"^\[\s*" + TIME + r"\s*-\s*" + TIME + r"\s*\]\s*(.*)$", re.IGNORECASE)  # "[6s-10s] text"


def parse_schedule(text):
    """Prompt schedule as [(start, end or None, text)] sorted by start (seconds at H3's 24 fps).
    Lines are "6s: text" (until the next line) or "[6s-10s] text" (H3's own timeline format).
    Lines without a time continue the previous entry; text with no times at all is one entry from 0 s."""
    entries = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().rstrip(":") == "timeline":
            continue
        m = LINE_RANGE.match(line)
        if m:
            entries.append([float(m.group(1)), float(m.group(2)), m.group(3).strip()])
            continue
        m = LINE_START.match(line)
        if m:
            entries.append([float(m.group(1)), None, m.group(2).strip()])
        elif entries:
            entries[-1][2] = (entries[-1][2] + "\n" + line).strip()
        else:
            entries.append([0.0, None, line])
    entries = [tuple(e) for e in entries if e[2]]
    entries.sort(key=lambda e: e[0])
    return entries


def split_timeline(prompt):
    """A prompt written in H3's timeline style: (scene text without the timeline, timeline entries)."""
    scene, timeline = [], []
    for raw in (prompt or "").splitlines():
        line = raw.strip()
        m = LINE_RANGE.match(line)
        if m:
            timeline.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
        elif line.lower().rstrip(":") == "timeline":
            continue
        else:
            scene.append(raw.rstrip())
    text = "\n".join(scene)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip(), sorted(timeline, key=lambda e: e[0])


CUT_MARK = re.compile(r"^\s*(?:\[\s*shot\s*\d*\s*\]\s*)?(?:cut\s*:\s*)?(?:hard\s+cut(?:\s+to)?\b\s*[:,.\-]?\s*)?",
                      re.IGNORECASE)
CUT_START = re.compile(r"^\s*(?:\[\s*shot\s*\d*\s*\]|cut\s*:|hard\s+cut\b)", re.IGNORECASE)


def is_cut(text):
    """A timeline line that starts a new shot (hard_cuts): it begins with "cut:", "[Shot N]" or "hard cut"."""
    return bool(CUT_START.match(text or ""))


def shot_text(text):
    """The line without its cut marker: the window that starts at the cut shows the new shot itself, so it is not
    told to cut (which would make it cut again inside itself)."""
    text = (text or "").strip()
    if not is_cut(text):
        return text
    rest = CUT_MARK.sub("", text, count=1).strip()
    return rest[:1].upper() + rest[1:] if rest else text


def place_lines(entries, kept=0.0, gap_end=float("inf"), shots=()):
    """The timeline as the windows use it. The first line always starts at 0 s, whatever its time.
    kept, gap_end: seconds where the part to make after a kept opening (Video Regenerate/Extend, Extend Video) starts
    and ends. A line that starts in the kept part counts as done there and is told to no window; but one that lies
    mostly in the part to make was only timed a little early, so it is moved to where that part starts. The first line
    is then judged by the time it is written with. shots: a line that starts a shot (hard_cuts) stays at its cut."""
    cuts = {i for _, i in shots}
    out = []
    for i, (s, e, text) in enumerate(entries):
        start = 0.0 if i == 0 else s
        if start < kept - MIN_LINE and i not in cuts:
            end = e if e is not None else (entries[i + 1][0] if i + 1 < len(entries) else gap_end)
            if min(end, gap_end) - max(s, kept) > max(0.0, end - s) / 2:
                start = kept
        out.append((start, e, text))
    return out


def plan_shots(entries, latent_t):
    """hard_cuts: [(first latent token of the shot, index of its first entry)] for each shot after the first.
    A cut line's time is snapped to the nearest 17-frame block (where a window can start); cuts that land on the
    same block, at 0 or within the last block are dropped."""
    total = frames_for_tokens(latent_t)
    shots, seen = [], {0}
    for i, (s, _, text) in enumerate(entries):
        if i == 0 or not is_cut(text):
            continue
        f = int(round(s * FPS / 17.0)) * 17
        t = f // 17 * CLIP_TOKENS
        if f <= 0 or t + 2 > latent_t - 2 or t in seen:
            logging.warning("MiniMax H3 Long Generation: the cut at {} ({}) is not used: it lands at frame {}, at the "
                            "start, the very end or on the same 17-frame block as another cut.".format(
                                fmt_s(s), text[:40], f))
            continue
        seen.add(t)
        shots.append((t, i))
    return shots


PICTURE_TAG = re.compile(r"<\s*Picture\s+(\d+)\s*>", re.IGNORECASE)


def shot_pictures(entries, shots):
    """hard_cuts: which <Picture N> each shot may use. A picture named in the timeline lines belongs to the shots
    whose lines name it; a picture named only in the scene text (e.g. the room) is shared by every shot.
    Returns ([set of picture numbers named in each shot's lines], set named in any line)."""
    starts = [0] + [i for _, i in shots] + [len(entries)]
    per_shot = []
    for k in range(len(starts) - 1):
        nums = set()
        for _, _, text in entries[starts[k]:starts[k + 1]]:
            nums |= {int(n) for n in PICTURE_TAG.findall(text)}
        per_shot.append(nums)
    return per_shot, set().union(*per_shot) if per_shot else set()


def renumber_pictures(text, keep):
    """Text for a shot that is given only the pictures in `keep` (sorted old numbers): every <Picture N> is
    renumbered to its place among them, and every scene sentence that names a dropped picture is left out."""
    new_num = {old: i + 1 for i, old in enumerate(keep)}
    out_lines = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        parts = [p for p in parts if all(int(n) in new_num for n in PICTURE_TAG.findall(p))]
        out_lines.append(" ".join(parts))
    text = "\n".join(out_lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return PICTURE_TAG.sub(lambda m: "<Picture {}>".format(new_num[int(m.group(1))]), text).strip()


def keep_image_refs(seq, keep, kind_of):
    """Keep only the image references whose number (1-based, counted among images) is in `keep`; videos and audio
    are kept as they are."""
    out, n = [], 0
    for x in seq:
        if kind_of(x) == "image":
            n += 1
            if n not in keep:
                continue
        out.append(x)
    return out


def auto_ends(line_frames, latent_t):
    """auto_windows: where each window ends, in latents, so that each timeline line gets a window of its own: a
    window ends at the last valid window end (17k+5 frames, 5k+2 latents) before the next line starts, so that line
    starts in the next window's new frames. line_frames: first frame of every line after the first."""
    ends = []
    for f in sorted(line_frames):
        if f < 5:
            continue
        e = (f - 5) // 17 * CLIP_TOKENS + 2
        if e < latent_t - 2 and (not ends or e > ends[-1]):
            ends.append(e)
    return ends + [latent_t]


def snap_late(second):
    """late_join: the frame a line's window is planned for. A window can only end on 17k+5 frames; when that is just one
    frame after the line starts, the line counts as starting there, so its window joins 0.04 s late instead of up to
    0.67 s early. Never later than MIN_LINE after the line, or the window before it would be told the line too."""
    f = int(round(second * FPS))
    return f + 1 if f % 17 == 4 and f + 1 - second * FPS <= 1.0 + 1e-6 else f


def plan_auto_windows(latent_t, line_frames, window_frames, overlap_frames, skip_tokens=0):
    """auto_windows: one window per timeline line, as long as the line (plus the frames carried in): a short line
    gets a short window. A line longer than window_frames is split into window_frames windows plus a shorter one
    for what is left. A line too short for a window of its own (under about 17 frames) joins the next one."""
    win = tokens_for_frames(window_frames) if window_frames > 0 else latent_t
    ov = tokens_for_frames(overlap_frames)
    windows, good = [], 0
    for e in auto_ends(line_frames, latent_t):
        start = 0 if not windows else max(windows[-1][0] + CLIP_TOKENS, (good - ov) // CLIP_TOKENS * CLIP_TOKENS)
        if e - start < CLIP_TOKENS + 2 or e <= good:
            continue                                   # nothing new to make: this line joins the next one
        if e - start <= win:
            windows.append((start, e - start))
        else:
            sub = plan_windows(e - start, window_frames, overlap_frames, 22, skip_tokens)
            windows += [(start + a, b) for a, b in sub]
        good = e - (skip_tokens if e < latent_t else 0)
    return windows


def plan_shot_windows(latent_t, shots, window_frames, overlap_frames, min_final_frames=0, skip_tokens=0,
                      auto_lines=None, first_line=0):
    """Windows for a video of several shots: each shot is planned on its own (plan_windows) and its first window
    starts at the cut. A shot's last window runs 2 latents (5 frames) past the cut, because a window is 5k+2
    latents long; the next shot's first window overwrites them. auto_lines: first frame of every line after the first
    (auto_windows); first_line: that of the first. Returns (windows, set of starts at a cut)."""
    starts = [0] + [t for t, _ in shots]
    windows, cut_at = [], set()
    for k, s0 in enumerate(starts):
        end = starts[k + 1] + 2 if k + 1 < len(starts) else latent_t
        if auto_lines is not None:
            f0 = frames_for_tokens(s0)
            # only this shot's own lines (auto_lines[j] is entry j + 1): the line of the next cut is not one of them,
            # or the shot would get a last short window with no line at all
            first, last = shots[k - 1][1] if k else 0, shots[k][1] if k < len(shots) else len(auto_lines) + 1
            lines = [f - f0 for f in auto_lines[first:last - 1] if f0 < f < frames_for_tokens(end)]
            if k == 0 and first_line > 0:
                lines.insert(0, first_line)
            seg = plan_auto_windows(end - s0, lines, window_frames, overlap_frames, skip_tokens)
        else:
            seg = plan_windows(end - s0, window_frames, overlap_frames, min_final_frames, skip_tokens)
        for a, b in seg:
            windows.append((s0 + a, b))
        if k > 0:
            cut_at.add(s0)
    return windows, cut_at


def fmt_s(x):
    return ("%.1f" % x).rstrip("0").rstrip(".") + "s"


# a line needs more than this many seconds inside a window to be told to it (about one frame)
MIN_LINE = 0.05


SPOKEN = re.compile(r"<d>.*?(?:</d>|$)|\"[^\"]*\"|\u201c[^\u201d]*\u201d", re.IGNORECASE | re.DOTALL)


# a line that has someone speak without quotes or <d>: "he says hello", "she whispers his name"
SPEAKS = (r"(?:say(?:s|ing)?|said|speak(?:s|ing)?|spoken|talk(?:s|ing)?|tell(?:s|ing)?|ask(?:s|ing)?|repl(?:y|ies|ying)|"
          r"answer(?:s|ing)?|whisper(?:s|ing)?|shout(?:s|ing)?|yell(?:s|ing)?|sing(?:s|ing)?|narrat(?:es|ing|or|ion))\b")
SPEAKS_VERB = re.compile(r"\b" + SPEAKS, re.IGNORECASE)
NOT_SPEAKING = re.compile(r"\b(?:nobody|no[ -]one|not|\w+n['\u2019]t|without|never|stops?|stopped)\s+(?:is\s+|anyone\s+)?"
                          + SPEAKS, re.IGNORECASE)


def has_speech(text):
    """True if someone speaks in a timeline line. When in doubt True: such a line is told to one window only, as a
    second window would say the words again."""
    return bool(SPOKEN.search(text) or SPEAKS_VERB.search(NOT_SPEAKING.sub(" ", text)))


WORDS_PER_S = 2.5       # automatic timing: talking speed
LINE_PAUSE = 1.0        # and the seconds around the words of a spoken line
SILENT_MIN = 2.0        # the least a line without spoken words needs


def untimed_lines(text):
    """The lines of a timeline that has no times at all, one action each; None when any line has a time."""
    lines = [r.strip() for r in (text or "").splitlines()]
    lines = [r for r in lines if r and not r.startswith("#") and r.lower().rstrip(":") != "timeline"]
    if not lines or any(LINE_RANGE.match(r) or LINE_START.match(r) for r in lines):
        return None
    return lines


def untimed_prompt(prompt):
    """(scene, lines) of a prompt whose "Timeline:" heading is followed by lines without times, else None."""
    rows = (prompt or "").splitlines()
    at = next((i for i, r in enumerate(rows) if r.strip().lower() == "timeline:"), None)
    if at is None or any(LINE_RANGE.match(r.strip()) for r in rows):
        return None
    lines = untimed_lines("\n".join(rows[at + 1:]))
    return ("\n".join(rows[:at]).strip(), lines) if lines else None


def spoken_words(text):
    """How many words are said in a timeline line (in <d> or quotes). Chinese and Japanese are written without spaces:
    a character there counts as about half a word."""
    said = " ".join(re.sub(r"</?d>|\[[^\]]*\]", " ", m, flags=re.IGNORECASE) for m in SPOKEN.findall(text))
    cjk = r"[\u3040-\u30ff\u3400-\u9fff]"
    return len(re.findall(cjk, said)) * 0.5 + len(re.findall(r"\w+(?:['\u2019-]\w+)*", re.sub(cjk, " ", said)))


def auto_times(lines, start, end, joins=()):
    """Automatic timing: [(start, end, text)] in seconds for lines without times, sharing the frames start..end. A spoken
    line gets the time its words need, the others share the rest equally; if there is too little for all, every line is
    cut by the same factor. Each line starts where a window can end (17k+5 frames), or at one of `joins` (the ends of
    fixed windows) when that is within 17 frames."""
    total, n = (end - start) / FPS, len(lines)
    words = [spoken_words(t) for t in lines]
    need = [w / WORDS_PER_S + LINE_PAUSE if w else SILENT_MIN for w in words]
    silent = words.count(0)
    if sum(need) > total:
        logging.warning("MiniMax H3 Long Generation: the {} timeline lines need about {:.0f} s, but there are only {:.1f} s: "
                        "every line gets less time than it needs. Make the video longer or use fewer lines.".format(
                            n, math.ceil(sum(need)), total))
    if sum(need) > total or not silent:
        need = [x * total / sum(need) for x in need]
    else:
        rest = (total - sum(x for x, w in zip(need, words) if w)) / silent
        need = [x if w else rest for x, w in zip(need, words)]
    at, t = [start], start
    for i in range(1, n):
        t += need[i - 1] * FPS
        lo = math.ceil((at[-1] + 17 - 5) / 17)            # every line at least 17 frames
        hi = (end - 17 * (n - i) - 5) // 17
        if lo > hi:                                       # more lines than the grid has room for
            at.append(max(at[-1], int(round(t))))
            continue
        f = min(max(int(round((t - 5) / 17)), lo), hi) * 17 + 5
        near = [j for j in joins if abs(j - t) <= 17 and lo * 17 + 5 <= j <= hi * 17 + 5]
        at.append(min(near, key=lambda j: abs(j - t)) if near else f)
    return [(a / FPS, b / FPS, text) for a, b, text in zip(at, at[1:] + [end], lines)]


def going_on_text(text):
    """What a window is told while a line that an earlier window was given still runs: the same shot goes on. A line
    without speech is repeated, as its action may still be running. Of a line with speech only the first sentence
    without speech is kept, usually the framing and the person: the rest was done along with the words."""
    text = shot_text(text)
    parts = re.split(r"(?<=[.!?\0])\s+", SPOKEN.sub("\0", text))
    quiet = [p for p in parts if p.strip() and "\0" not in p]
    seen = " ".join(quiet if len(quiet) == len(parts) else quiet[:1]).strip()
    seen = re.sub(r"^the (?:shot|scene) (?:opens|starts|begins) (?:directly )?(?:on|with) ", "", seen, flags=re.IGNORECASE)
    if not seen:
        seen = " and ".join(dict.fromkeys("<Picture {}>".format(n) for n in h3_memory.PICTURE_TAG.findall(text)))
    if seen and seen[-1] not in ".!?":
        seen += "."
    return ("The same shot goes on without a cut, with the same framing and only the people already in it. "
            + ("It still shows: " + seen + " " if seen else "") + "Nobody speaks.")


def running_line(entries, new_from, since=0.0, snap=0.0):
    """Index of the line that started before new_from (and not before `since`, with the same leeway as
    window_timeline, so a line that some window is told always counts) and still runs there, or None. None
    also when another line starts there, up to `snap` seconds later (window_timeline moves that one to new_from)."""
    out = None
    if any(-MIN_LINE <= s - new_from <= snap + 1e-6 for s, _, _ in entries):
        return None
    for i, (start, e, _) in enumerate(entries):
        end = e if e is not None else (entries[i + 1][0] if i + 1 < len(entries) else float("inf"))
        if start >= since - MIN_LINE and new_from - start > MIN_LINE and end - new_from > MIN_LINE:
            out = i
    return out


def window_timeline(entries, ws, we, new_from=None, snap=0.0, going_on=None, silent_since=None,
                    carried_only=False):
    """Timeline lines for a window [ws, we) seconds, in the window's own time (it starts at 0 s).
    Every action that falls inside the window is listed, even one that starts near its end, so H3 sees
    what is coming and sets it up inside the same shot instead of cutting to it in the next window.
    new_from: second where the window's new frames start (after the carried frames). An action that starts
    before it was already given to an earlier window, so it is left out: a window is told only what is
    still to come, and does not do an action (or say a line) a second time.
    silent_since: lines without speech that start at this second or later are the exception: every window they run
    through is told them, also for the carried frames, so it knows what is in the shot and what is still happening.
    Without that, a long action was told to its first window alone and H3 fell back to the scene.
    carried_only (auto_windows): such a line is told for the carried frames alone, up to new_from; what goes on after
    that is said by going_on.
    An action that starts within MIN_LINE of a window's end is too late for that window, so the next one gets it.
    snap (auto_windows): when the first line still to come starts up to `snap` seconds after new_from, it starts at
    new_from instead. A window can only end on H3's 17-frame grid, so it ends a little before the next line's time;
    without this, those frames have no line and H3 fills them with something of its own.
    going_on (auto_windows): index of the line that an earlier window was told and that still runs at new_from. Until
    the next line, or its own end, the window is told that this shot goes on (going_on_text)."""
    lines, carried, first, next_at = [], [], True, we
    for i, (start, e, text) in enumerate(entries):
        if new_from is not None and new_from > ws + 1e-6:
            if new_from - start > MIN_LINE:
                if silent_since is None or start < silent_since - MIN_LINE or has_speech(text):
                    continue
                if carried_only:
                    end = e if e is not None else (entries[i + 1][0] if i + 1 < len(entries) else float("inf"))
                    a, b = max(start, ws), min(end, new_from)
                    if b - a > MIN_LINE:
                        carried.append("[{}-{}] {}".format(fmt_s(a - ws), fmt_s(b - ws), text))
                    continue
            else:
                start = max(start, new_from)
        end = e if e is not None else (entries[i + 1][0] if i + 1 < len(entries) else float("inf"))
        if first and new_from is not None and 0 < start - new_from <= snap + 1e-6:
            start = new_from
        first = False
        a, b = max(start, ws), min(end, we)
        if b - a > MIN_LINE:
            lines.append("[{}-{}] {}".format(fmt_s(a - ws), fmt_s(b - ws), text))
            next_at = min(next_at, a)
    if going_on is not None:
        _, e, text = entries[going_on]
        end = next_at if e is None else min(e, next_at)
        if end - new_from > MIN_LINE:
            lines.insert(0, "[{}-{}] {}".format(fmt_s(new_from - ws), fmt_s(end - ws), going_on_text(text)))
    return carried + lines


def window_prompt(scene, lines, continuous):
    parts = [scene] if scene else []
    if lines:
        parts.append("Timeline:\n" + "\n".join(lines))
    if continuous:
        parts.append("One continuous shot, no cuts.")
    return "\n\n".join(parts)


def image_frames(n_images, keyframe_indices, total_frames):
    """Frames that Image to Video's prompt images belong to: [first, last] for two, first or last for one."""
    last = total_frames - 1
    if n_images == 2:
        return [0, last]
    if n_images == 1:
        return [0] if (0 in keyframe_indices or last not in keyframe_indices) else [last]
    return [None] * n_images


class WindowsWrapper:
    def __init__(self, window_frames, overlap_frames, carry_overlap, tile_h, tile_w, tile_overlap, crop_images,
                 min_final_frames=0, tile_audio="generate_once", color_match=False, tile_carry="own_tile",
                 plate=None, vae=None, plate_scale=1.0, schedule=None, image_policy="own_window", continuous=True,
                 tile_counts=None, carry_frames=0, carry_mode="guide", skip_tail=False, keystone=False,
                 keystone_step=1, audio_fade_ticks=0, hard_cuts=False, auto_windows=False, memory_frames=0,
                 voice_memory=False, memory_vae=None, look_lock=False, keystone_strength="normal",
                 late_join=False, window_setting="window_frames", auto_time=None, skip_kept=False):
        self.schedule = schedule          # None = V2V node; a list (maybe empty) = Long Generation node
        self.image_policy = image_policy
        self.continuous = continuous
        self.window_frames = window_frames
        self.plate = (plate, vae, plate_scale) if plate is not None and vae is not None else None
        self.tile_carry = tile_carry
        self.tile_audio = tile_audio
        self.color_match = color_match
        self.overlap_frames = overlap_frames
        self.min_final_frames = min_final_frames
        self.carry_overlap = carry_overlap
        self.tile_h, self.tile_w, self.tile_overlap = tile_h, tile_w, tile_overlap
        self.tile_counts = tile_counts    # (across, down): tile size follows from the frame size at sampling time
        self.carry_frames = carry_frames  # 0 = the whole overlap; else only the last carry_frames of it guide the window
        self.crop_images = crop_images
        # guide: the carried frames are a guide clip and the window regenerates its overlap (crossfaded);
        # prefix: the carried frames are put into the window itself as clean, frozen frames (denoise mask 0):
        # nothing is regenerated, no extra tokens, and the hand-off is exact
        self.carry_mode = carry_mode
        self.tile_sync = tile_carry == "sync"  # tiles take every sampling step together, overlaps averaged each step
        # drop the last 17 frames of each window (not the last window) before carrying: H3's final frames are a bit
        # softer and its motion winds down there; the next window starts 17 frames earlier and makes them again
        self.skip_tail = skip_tail
        # keystone (prefix mode): from keystone_step on, the model sees window 1's first frame (made before any drift)
        # in place of each later window's first frame; the window's real first frame stays in the result
        self.keystone = keystone
        self.keystone_step = keystone_step
        self.keystone_strong = keystone_strength == "strong"  # not just the first frame: all carried ones but the last
        self.key_state = None             # set per window while it samples; read by KeystoneWrapper
        # prefix mode: the last audio_fade_ticks of the held audio are partly regenerated (mask ramping 0 -> 1), so
        # the sound joins the new part smoothly instead of switching at one tick
        self.audio_fade_ticks = audio_fade_ticks
        # Long Generation: timeline lines starting with "cut:", "[Shot N]" or "hard cut" start a new shot; a new
        # window starts at each cut and nothing (frames, audio, crossfade) is carried across it
        self.hard_cuts = hard_cuts
        # Long Generation: one window per timeline line, as long as that line (window_frames = the longest window)
        self.auto_windows = auto_windows
        # auto_windows: a window may end one frame after the next line starts (snap_late). Off in the OLD node, so
        # saved workflows keep their windows
        self.late_join = late_join
        # automatic timing of lines without times: None = off (the OLD node), else the prompt_schedule text. The times
        # depend on the video's length, so they are worked out for every run (time_lines)
        self.auto_time = auto_time
        self.window_setting = window_setting    # the node's name for window_frames, for the console
        # Long Generation: earlier stills / voices given to later windows as references (h3_memory)
        self.memory_frames = memory_frames
        self.voice_memory = voice_memory
        self.memory_vae = memory_vae      # decodes the stills for the text encoder; None = the DiT alone sees them
        # Long Generation: pull each window's colour and brightness back to its shot's first window (h3_look)
        self.look_lock = look_lock
        # a window with nothing to make (all of it frozen by the noise mask, e.g. Extend Video) is not sampled.
        # Off in the V2V OLD node
        self.skip_kept = skip_kept
        self.warned = set()

    def time_lines(self, guider, start, end, windows):
        """Automatic timing: give the lines without times (in prompt_schedule, or under "Timeline:" in the prompt) their
        times for this run. A prompt gets them written in as [start-end] lines, in a copy of the conditioning."""
        joins = []
        if not self.auto_windows and not self.hard_cuts:
            skip = CLIP_TOKENS if self.skip_tail else 0
            joins = [frames_for_tokens(a + b - skip) for a, b in windows[:-1]]
        shown = False

        def timed(lines):
            nonlocal shown
            out = auto_times(lines, start, end, joins)
            if not shown:
                shown = True
                logging.info("MiniMax H3 Long Generation: automatic timing, no times were written:\n{}".format("\n".join(
                    "[{:.2f}s-{:.2f}s] {}".format(*e) for e in out)))
            return out
        lines = untimed_lines(self.auto_time)
        if lines:
            self.schedule = timed(lines)
        conds = {}
        for name in sorted(guider.conds, key=lambda k: k != "positive"):
            conds[name] = []
            for c in guider.conds[name]:
                src = c.get(TEXT_SOURCE)
                found = untimed_prompt(src["text"]) if src is not None else None
                if found is not None:
                    # prompt_schedule wins over the prompt's own lines, which are then only taken out of the scene
                    rows = self.schedule or timed(found[1])
                    text = found[0] + "\n\nTimeline:\n" + "\n".join(
                        "[{:.4f}s-{:.4f}s] {}".format(a, end / FPS if b is None else b, t.replace("\n", " ")) for a, b, t in rows)
                    c = dict(c, **{TEXT_SOURCE: dict(src, text=text.strip())})
                conds[name].append(c)
        guider.conds = {k: conds[k] for k in guider.conds}

    def cut_entries(self, guider):
        """The timeline the cuts come from: prompt_schedule, or the [start-end] lines of the conditioning prompt."""
        if self.schedule:
            return self.schedule
        for lst in guider.conds.values():
            for c in lst:
                src = c.get(TEXT_SOURCE)
                if src is not None:
                    return split_timeline(src["text"])[1]
        return []

    def kept_windows(self, windows, cut_at, masks, vshape, ashape, sigmas, model_options, split_space):
        """The first latent of every window with nothing to make: its noise mask is 0 everywhere (after the carried
        frames, with prefix), picture and sound. The sampler would hand such a window back as it is."""
        # sigmas that stop above 0 (split sampling) give kept frames back noisy, and a denoise_mask_function
        # (Differential Diffusion) may open a mask of 0: those windows have to be sampled
        if not self.skip_kept or masks is None or float(sigmas[-1]) != 0 or "denoise_mask_function" in (model_options or {}):
            return set()
        mask_v, mask_a = masks[0].expand(vshape), masks[1].expand(ashape)
        skip = CLIP_TOKENS if self.skip_tail else 0
        idle, good_t, good_a, done_t, done_a = set(), 0, 0, 0, 0
        for wi, (t0, tn) in enumerate(windows):
            last = wi == len(windows) - 1
            a0 = 0 if t0 == 0 else min(audio_ticks(frames_for_tokens(t0)), ashape[-1])      # as in __call__
            a1 = ashape[-1] if last else min(ashape[-1], a0 + audio_ticks(frames_for_tokens(tn)))
            starts = [(t0, a0)]
            if (self.carry_overlap and self.carry_mode == "prefix" and good_t > t0 and t0 not in cut_at
                    and not self.audio_fade_ticks):
                carry_t = tokens_for_frames(frames_for_tokens(good_t - t0))
                starts.append((t0 + carry_t, max(a0, a0 + min(good_a - a0, audio_ticks(frames_for_tokens(carry_t))))))
            keeps_sound = split_space and self.tile_audio == "keep_input"     # the input's sound is used in any case
            for t, a in starts:
                if not bool(mask_v[:, :, t:t0 + tn].any()) and (keeps_sound or not bool(mask_a[..., a:a1].any())):
                    idle.add(t0)
            done_t, done_a = max(done_t, t0 + tn), max(done_a, a1)
            good_t = done_t - (0 if last else skip)
            good_a = done_a if last else min(done_a, audio_ticks(frames_for_tokens(good_t)))
        return idle

    def generation_state(self, windows, conds, latent_t, frozen=0, shots=(), cut_at=(), gap_end=None, idle=()):
        """Long Generation node: each window's prompt is the scene plus a timeline in the window's own time
        (H3's native prompt format), and Image to Video's first/last images only in their own window."""
        sources = [c[TEXT_SOURCE] for lst in conds.values() for c in lst if c.get(TEXT_SOURCE) is not None]
        if self.schedule and not sources:
            logging.warning("MiniMax H3 Long Generation: prompt_schedule needs the CLIP routed through this node "
                            "into Image to Video or Reference to Video; every window uses the full prompt.")
        total = frames_for_tokens(latent_t)
        gap_end = total if gap_end is None else gap_end      # where the part after the frozen frames ends (place_lines)
        cache = {}
        # where each window's new frames start: windows run one after another, and everything before that frame
        # was made (and its actions told) by earlier windows
        new_at, done = {}, 0
        skip = CLIP_TOKENS if self.skip_tail else 0
        for t0, tn in windows:
            f0 = frames_for_tokens(t0)
            # frames frozen at the start of the latent (Extend Video) are already made too
            new_at[f0] = f0 if t0 in cut_at else max(f0, frozen, frames_for_tokens(done) if self.carry_overlap else 0)
            done = max(done, t0 + tn - skip)   # a skipped tail is made again by the next window
        snap = 16 / FPS if self.auto_windows else 0.0
        shot_starts = [0] + [t for t, _ in shots]
        pics = None
        if shots:
            ents = self.schedule or (split_timeline(sources[0]["text"])[1] if sources else [])
            n_img = max([sum(1 for it in (src.get("items") or []) if it["type"] == "image") for src in sources] or [0])
            per_shot, named = shot_pictures(ents, shots)
            shared = {n for n in range(1, n_img + 1) if n not in named}
            # only Reference to Video's pictures are dealt out to the shots. Without any (Image to Video, whose pictures
            # are its first / last image) every shot keeps its text as written
            if n_img:
                pics = [sorted((p | shared) & set(range(1, n_img + 1))) for p in per_shot]
            if pics and any(len(p) < n_img for p in pics):
                logging.info("MiniMax H3 Long Generation: each shot gets only the pictures its lines name (plus "
                             "those named only in the scene): {}.".format("; ".join(
                                 "shot {}: {}".format(k + 1, ", ".join("<Picture {}>".format(n) for n in p) or "none")
                                 for k, p in enumerate(pics))))

        def shot_of(f0):
            return max(i for i, st in enumerate(shot_starts) if frames_for_tokens(st) <= f0)

        def window_pictures(f0):
            """hard_cuts: the (old) picture numbers this window's shot is given, or None for all."""
            return pics[shot_of(f0)] if pics is not None else None

        def shot_entries(entries, f0):
            """The lines as place_lines puts them. hard_cuts: only those of the shot this window belongs to, the cut
            line moved to the shot's start (where it was snapped to) and without its cut marker."""
            entries = place_lines(entries, frozen / FPS, gap_end / FPS, shots)
            if not shots or not entries:
                return entries
            k = shot_of(f0)
            first = 0 if k == 0 else shots[k - 1][1]
            last = shots[k][1] if k < len(shots) else len(entries)
            start = frames_for_tokens(shot_starts[k]) / FPS
            out = []
            for i in range(first, last):
                s0, e0, text = entries[i]
                if k > 0 and i == first:
                    s0 = start
                out.append((max(s0, start), e0, shot_text(text)))
            return out
        if frozen:
            logging.info("MiniMax H3 Long Generation: frames 0-{} are kept from your video; lines that lie mostly "
                         "before {:.2f} s are left out of the timeline.".format(frozen - 1, frozen / FPS))
            written = self.schedule or (split_timeline(sources[0]["text"])[1] if sources else [])
            for (s0, _, text), (s1, _, _) in zip(written, place_lines(written, frozen / FPS, gap_end / FPS, shots)):
                if s1 - s0 > MIN_LINE:
                    logging.info("MiniMax H3 Long Generation: the line at {} starts at {:.2f} s, where the kept part "
                                 "ends: \"{}\"".format(fmt_s(s0), s1, text if len(text) <= 80 else text[:77] + "..."))

        def going_on(entries, f0):
            """auto_windows: the line a window goes on with (it was too long for the window that was told it)."""
            if not self.auto_windows or new_at.get(f0, f0) <= f0:
                return None                        # nothing before this window's new frames
            return running_line(entries, new_at[f0] / FPS, frozen / FPS, snap)

        def compose(prompt, f0, frames):
            key = (prompt, f0, frames)
            if key not in cache:
                scene, timeline = split_timeline(prompt)
                entries = shot_entries(self.schedule or timeline, f0)
                if not entries:
                    cache[key] = prompt if not self.continuous else window_prompt(prompt.strip(), [], True)
                else:
                    cache[key] = window_prompt(scene, window_timeline(entries, f0 / FPS, (f0 + frames) / FPS,
                                                                          new_at.get(f0, f0) / FPS,
                                                                          snap, going_on(entries, f0),
                                                                          frozen / FPS, self.auto_windows),
                                               self.continuous)
                keep = window_pictures(f0)
                if keep is not None:
                    cache[key] = renumber_pictures(cache[key], keep)
            return cache[key]

        for k, (t0, tn) in enumerate(windows):
            f0, f1 = frames_for_tokens(t0), frames_for_tokens(t0 + tn)
            for src in sources[:1] if t0 not in idle else []:
                logging.info("MiniMax H3 Long Generation: window {} ({:.1f}-{:.1f} s) prompt:\n{}".format(
                    k + 1, f0 / FPS, f1 / FPS, compose(src["text"], f0, f1 - f0)))
        if self.auto_windows and sources:
            # a spoken line that is split: say which window_frames keeps it whole
            split = {}
            for k, (t0, tn) in enumerate(windows[1:], 1):
                f0 = frames_for_tokens(t0)
                entries = shot_entries(self.schedule or split_timeline(sources[0]["text"])[1], f0)
                i = going_on(entries, f0) if entries else None
                if i is not None and SPOKEN.search(entries[i][2]):
                    line = (shot_of(f0), i)
                    first = split[line][0] if line in split else frames_for_tokens(windows[k - 1][0])
                    split[line] = (first, frames_for_tokens(t0 + tn), entries[i])
            for first, end, (s, _, text) in split.values():
                logging.warning("MiniMax H3 Long Generation: the spoken line at {} is longer than {} ({}), so "
                                "its last part is a window of its own, told to go on without speech. {} {} keeps "
                                "it whole: \"{}\"".format(fmt_s(s), self.window_setting, self.window_frames,
                                                        self.window_setting, end - first,
                                                        text if len(text) <= 80 else text[:77] + "..."))
        img_at = {}
        for lst in conds.values():
            for c in lst:
                src = c.get(TEXT_SOURCE)
                if src is not None and src.get("images") is not None:
                    kfi = {kf["resolved_frame_index"] for kf in (c.get("minimax_keyframes") or [])}
                    img_at[id(src)] = image_frames(len(src["images"]), kfi, total)
        return {"compose": compose, "image_frames": img_at, "policy": self.image_policy, "pictures": window_pictures,
                "new_at": new_at}

    def plan_memory(self, windows, conds, latent_t, new_at, shots=(), kept=0, gap_end=None):
        """{window start: WindowMemory} for the windows that get stills or voices from earlier ones."""
        if not self.memory_frames and not self.voice_memory:
            return {}
        positive = conds.get("positive") or []
        source = next((c[TEXT_SOURCE] for c in positive if c.get(TEXT_SOURCE) is not None), None)
        entries = self.schedule or (split_timeline(source["text"])[1] if source is not None else [])
        total = frames_for_tokens(latent_t)
        entries = place_lines(entries, kept / FPS, (total if gap_end is None else gap_end) / FPS, shots)
        cuts = [frames_for_tokens(t) for t, _ in shots]
        for f, (_, i) in zip(cuts, shots):
            entries[i] = (f / FPS,) + tuple(entries[i][1:])       # a cut line starts where the cut was snapped to
        # (first token, first new frame, end): a shot's last window ends at the cut
        wins = [(t0, new_at[frames_for_tokens(t0)], min([frames_for_tokens(t0 + tn)] + [f for f in cuts if f > frames_for_tokens(t0)]))
                for t0, tn in windows]
        # the window that is told each line: the one whose new frames the line starts in
        late = MIN_LINE * FPS
        told = [next((k for k, (_, new, end) in enumerate(wins) if new - late <= s * FPS < end - late), None)
                for i, (s, _, _) in enumerate(entries)]
        stills = h3_memory.still_candidates(entries, total)
        bank, own_audio, own_ticks = {}, 0, 0
        if self.voice_memory:
            if source is None:
                logging.warning("MiniMax H3 Long Generation: voice_memory needs the CLIP routed through this node; it "
                                "is not used.")
            else:
                bank = h3_memory.voice_bank(entries, total, [wins[k][2] if k is not None else total for k in told],
                                            audio_ticks)
                for n in h3_memory.given_voices(source["text"]):
                    bank.pop(n, None)          # the user gave this person a voice
                own = [b["ref_audio_t"] for b in (positive[0].get("minimax_refs") or []) if b.get("ref_audio_t")]
                own_audio, own_ticks = len(own), sum(own)
        out = {}
        for k, (t0, new, _) in enumerate(wins):
            lines = [entries[i][2] for i, w in enumerate(told) if w == k]
            # a window with no line of its own goes on with the last one
            going_on = lines or [entries[i][2] for i, w in enumerate(told) if w is not None and w < k][-1:]
            wanted = set().union(*[h3_memory.pictures_in(x) for x in going_on])
            new_t = t0 + next(n for n in range(latent_t - t0 + 1) if frames_for_tokens(t0 + n) >= new)
            picked = h3_memory.pick_stills(stills, self.memory_frames, t0, new_t, wanted) if k else []
            who = list(dict.fromkeys(n for x in lines for n in h3_memory.speakers(x)))
            voices = h3_memory.pick_voices(bank, who, new, frames_for_tokens(t0), audio_ticks, own_audio, own_ticks) if k else []
            if picked or voices:
                out[t0] = h3_memory.WindowMemory(picked, voices, self.memory_vae is not None and source is not None)
                logging.info("MiniMax H3 Long Generation: window {} remembers {}.".format(k + 1, "; ".join(
                    (["stills at frame " + ", ".join(str(frames_for_tokens(t)) for t in picked)] if picked else []) +
                    ["the voice of S{} from {:.1f}-{:.1f} s".format(n, a / h3_memory.AUDIO_TICKS, b / h3_memory.AUDIO_TICKS)
                     for n, a, b in voices])))
        if self.memory_frames and self.memory_vae is None:
            logging.info("MiniMax H3 Long Generation: memory_frames without a vae: the text encoder does not see the "
                         "stills, so they weigh less. Connect the video VAE for the full effect.")
        return out

    def fill_memory(self, mem, out_v, out_a, pixels):
        """Take a window's stills and voices from what is finished. pixels: decoded stills, kept for later windows."""
        h, w = out_v.shape[-2] // 2 * 2, out_v.shape[-1] // 2 * 2
        mem.latents = [out_v[:, :, t:t + 1, :h, :w].clone() for t in mem.stills]
        mem.audio = [out_a[..., a:b].clone() for _, a, b in mem.voices]
        if mem.stills_seen:
            for t, z in zip(mem.stills, mem.latents):
                if t not in pixels:
                    img = self.memory_vae.decode(z)
                    pixels[t] = img.reshape((-1,) + tuple(img.shape[-3:]))[:1, ..., :3]
            mem.pixels = [pixels[t] for t in mem.stills]

    @staticmethod
    def prefix_window(lat_w, lat_a, mask_w, mask_a, c_lat, c_audio, a_off, device, fade=0):
        """prefix carry: put the carried frames (c_lat, first tokens of the window) and their audio (c_audio, from
        audio tick a_off of the window) into the window latent, and mark them clean (mask 0) so they are kept.
        The mask goes on `device` (the sampling device), where the sampler expects denoise masks to be."""
        lat_w, lat_a = lat_w.clone(), lat_a.clone()
        mask_w = torch.ones(lat_w.shape, dtype=lat_w.dtype, device=device) if mask_w is None else mask_w.to(device).clone()
        mask_a = torch.ones(lat_a.shape, dtype=lat_a.dtype, device=device) if mask_a is None else mask_a.to(device).clone()
        n = c_lat.shape[2]
        lat_w[:, :, :n] = c_lat.to(lat_w.dtype)
        mask_w[:, :, :n] = 0
        if c_audio is not None and c_audio.shape[-1] > 0:
            na = c_audio.shape[-1]
            lat_a[..., a_off:a_off + na] = c_audio.to(lat_a.dtype)
            mask_a[..., a_off:a_off + na] = 0
            fade = min(int(fade), na)
            if fade > 0:
                # the last `fade` held ticks are partly regenerated, more toward the join (a mask between 0 and 1
                # runs that tick at mask x sigma), so the held sound hands over smoothly
                ramp = torch.arange(1, fade + 1, dtype=mask_a.dtype, device=mask_a.device) / (fade + 1)
                mask_a[..., a_off + na - fade:a_off + na] = ramp
        return comfy.utils.pack_latents([lat_w, lat_a])[0], comfy.utils.pack_latents([mask_w, mask_a])[0]

    @staticmethod
    def user_frames(conds, mask_v, t0, t1):
        """True if the user put a picture or clip of their own into these latent frames: a guide, or frozen frames."""
        if mask_v is not None and bool((mask_v[:, :, t0:t1] < 1).any()):
            return True
        f0, f1 = frames_for_tokens(t0), frames_for_tokens(t1)
        for lst in conds.values():
            for c in lst:
                for kf in c.get("minimax_keyframes") or []:
                    lat = kf.get("latent")
                    if lat is not None:
                        a = kf["resolved_frame_index"]
                        if a < f1 and a + frames_for_tokens(lat.shape[2]) > f0:
                            return True
        return False

    @staticmethod
    def keystone_frames(key_lat, carry_t):
        """The clean frames shown in place of the first carried ones. The last KEYSTONE_KEEP carried latents always stay
        real, as the motion and the join depend on them. Windows start on 17-frame blocks, so frame n of window 1
        stands in for frame n of any window."""
        return key_lat[:, :, :max(1, carry_t - KEYSTONE_KEEP)]

    @staticmethod
    def keystone_state(guider, p_lat, shapes, key_lat):
        """What KeystoneWrapper needs for one window: its real first frame(s) and the keystone in their place, both in
        the model's latent space (as the sampler holds them)."""
        n = key_lat.shape[2]
        model = guider.model_patcher.model
        saved = getattr(model, "latent_shapes", None)
        try:
            model.latent_shapes = shapes
            real = comfy.utils.unpack_latents(model.process_latent_in(p_lat), shapes)
            v, a = real[0].clone(), real[1]
            raw_v, raw_a = comfy.utils.unpack_latents(p_lat, shapes)[:2]
            raw_v = raw_v.clone()
            raw_v[:, :, :n] = key_lat.to(raw_v.dtype)
            key = comfy.utils.unpack_latents(model.process_latent_in(comfy.utils.pack_latents([raw_v, raw_a])[0]), shapes)[0]
        finally:
            model.latent_shapes = saved
        return {"real": v[:, :, :n].clone(), "key": key[:, :, :n].clone(), "used": 0}

    def sample_window_sync(self, executor, guider, tile_conds, tile_shapes, boxes, weights, p_noise, p_lat, p_mask,
                           shapes, sampler, sigmas, disable_pbar, seed):
        """Sample one window over the whole frame, with every model call split into the tiles: each tile is
        predicted with its own conditioning, and the tiles' predictions are feather-blended after every step,
        so neighbouring tiles agree on what is where (no ghosting where a moving subject crosses a seam).
        Each model call still sees one tile, so VRAM use is the same as tiling one after another."""
        state = {}

        def predict(x, timestep, model_options={}, seed=None):
            model = guider.inner_model
            full = model.latent_shapes
            try:
                if "conds" not in state:
                    state["conds"] = []
                    for tc, ts, (y0, y1, x0, x1) in zip(tile_conds, tile_shapes, boxes):
                        model.latent_shapes = ts
                        z = comfy.utils.pack_latents([torch.zeros(ts[0], device=x.device), torch.zeros(ts[1], device=x.device)])[0]
                        m = None
                        if p_mask is not None:
                            mv, ma = comfy.utils.unpack_latents(p_mask.to(x.device), shapes)[:2]
                            m = comfy.utils.pack_latents([mv.expand(shapes[0])[..., y0:y1, x0:x1], ma.expand(shapes[1])])[0]
                        state["conds"].append(comfy.samplers.process_conds(
                            model, z, {k: v[:] for k, v in tc.items()}, x.device, None, m, seed, latent_shapes=ts))
                    state["w"] = [w.to(x.device, x.dtype) for w in weights]
                    wsum = torch.zeros(shapes[0][-2:], device=x.device, dtype=x.dtype)
                    for w, (y0, y1, x0, x1) in zip(state["w"], boxes):
                        wsum[y0:y1, x0:x1] += w
                    state["wsum"] = wsum
                xv, xa = comfy.utils.unpack_latents(x, full)[:2]
                acc = torch.zeros_like(xv)
                out_a = None
                for c, ts, w, (y0, y1, x0, x1) in zip(state["conds"], tile_shapes, state["w"], boxes):
                    model.latent_shapes = ts
                    xt = comfy.utils.pack_latents([xv[..., y0:y1, x0:x1].contiguous(), xa])[0]
                    o = comfy.samplers.sampling_function(model, xt, timestep, c.get("negative", None), c.get("positive", None),
                                                         guider.cfg, model_options=model_options, seed=seed)
                    ov, oa = comfy.utils.unpack_latents(o, ts)[:2]
                    acc[..., y0:y1, x0:x1] += ov * w
                    if out_a is None:
                        out_a = oa  # one soundtrack: the first tile's
                return comfy.utils.pack_latents([acc / state["wsum"], out_a.reshape(xa.shape)])[0]
            finally:
                model.latent_shapes = full

        # load the model for one tile's size, not the whole frame (each model call only sees one tile)
        tile_n = max(math.prod(ts[0][1:]) + math.prod(ts[1][1:]) for ts in tile_shapes)
        orig_prepare = comfy.sampler_helpers.prepare_sampling

        def prepare(model, noise_shape, *a, **kw):
            return orig_prepare(model, list(noise_shape[:-1]) + [tile_n], *a, **kw)
        guider.conds = tile_conds[0]
        guider.predict_noise = predict
        comfy.sampler_helpers.prepare_sampling = prepare
        try:
            res = executor(p_noise, p_lat, sampler, sigmas, p_mask, None, disable_pbar, seed, latent_shapes=shapes)
        finally:
            comfy.sampler_helpers.prepare_sampling = orig_prepare
            del guider.predict_noise
        rv, ra = comfy.utils.unpack_latents(res, shapes)[:2]
        return rv.float().cpu(), ra.float().cpu()

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                 disable_pbar=False, seed=None, latent_shapes=None):
        if latent_shapes is None or len(latent_shapes) < 2 or len(latent_shapes[0]) != 5:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        vshape, ashape = latent_shapes[0], latent_shapes[1]
        latent_t, lat_h, lat_w, audio_t = vshape[2], vshape[3], vshape[4], ashape[-1]
        skip = CLIP_TOKENS if self.skip_tail else 0
        windows = plan_windows(latent_t, self.window_frames, self.overlap_frames, self.min_final_frames, skip)
        masks = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[:2] if denoise_mask is not None else None
        kept, gap_end = 0, frames_for_tokens(latent_t)
        if masks is not None and self.schedule is not None:
            kept, gap_end = kept_gap(masks[0])
        if self.auto_time is not None:
            self.time_lines(executor.class_obj, kept, gap_end, windows)
        cut_at, shots = set(), []
        auto_lines, first_line = None, 0
        if self.hard_cuts and self.schedule is not None:
            shots = plan_shots(self.cut_entries(executor.class_obj), latent_t)
        if self.auto_windows and self.schedule is not None:
            ents = place_lines(self.cut_entries(executor.class_obj), kept / FPS, gap_end / FPS, shots)
            frame_of = snap_late if self.late_join else lambda s0: int(round(s0 * FPS))
            auto_lines = [frame_of(s0) for s0, _, _ in ents[1:]]
            if ents:
                first_line = int(round(ents[0][0] * FPS))          # 0, unless it was moved to the end of a kept opening
                windows = plan_auto_windows(latent_t, ([first_line] if first_line else []) + auto_lines,
                                            self.window_frames, self.overlap_frames, skip)
                logging.info("MiniMax H3 Long Generation: auto windows, one per timeline line: {}.".format(", ".join(
                    "{}-{}".format(frames_for_tokens(a), frames_for_tokens(a + b) - 1) for a, b in windows)))
        if shots:
            windows, cut_at = plan_shot_windows(latent_t, shots, self.window_frames, self.overlap_frames,
                                                self.min_final_frames, skip, auto_lines, first_line)
            logging.info("MiniMax H3 Long Generation: hard cuts at {} ({} shots, {} windows); nothing is carried "
                         "across a cut.".format(", ".join("frame {} ({:.2f} s)".format(
                             frames_for_tokens(t), frames_for_tokens(t) / FPS) for t, _ in shots),
                             len(shots) + 1, len(windows)))
        if self.tile_counts is not None:
            xs = plan_tiles_count(lat_w, self.tile_counts[0], self.tile_overlap)
            ys = plan_tiles_count(lat_h, self.tile_counts[1], self.tile_overlap)
            if (len(xs), len(ys)) != tuple(self.tile_counts) and "tile_count" not in self.warned:
                self.warned.add("tile_count")
                logging.warning("MiniMax H3 windows: {} x {} tiles asked, {} x {} fit with this tile_overlap on a {} x {} frame.".format(
                    self.tile_counts[0], self.tile_counts[1], len(xs), len(ys), lat_w * 16, lat_h * 16))
            if len(ys) > 1 or len(xs) > 1:
                logging.info("MiniMax H3 windows: {} x {} tiles of about {} x {} px (overlap at least {} px) for a {} x {} frame.".format(
                    len(xs), len(ys), (xs[0][1] - xs[0][0]) * 16, (ys[0][1] - ys[0][0]) * 16, self.tile_overlap * 16,
                    lat_w * 16, lat_h * 16))
        else:
            ys = plan_tiles(lat_h, self.tile_h, self.tile_overlap)
            xs = plan_tiles(lat_w, self.tile_w, self.tile_overlap)
        if len(windows) == 1 and len(ys) == 1 and len(xs) == 1:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)

        guider = executor.class_obj
        base_conds = {k: [c.copy() for c in v] for k, v in guider.conds.items()}
        tiles = [(yi, xi) for yi in range(len(ys)) for xi in range(len(xs))]
        split_space = len(tiles) > 1

        noise_v, noise_a = comfy.utils.unpack_latents(noise, latent_shapes)[:2]
        lat_v, lat_a = comfy.utils.unpack_latents(latent_image, latent_shapes)[:2]
        out_v = torch.zeros(vshape, dtype=torch.float32)
        out_a = torch.zeros(ashape, dtype=torch.float32)

        idle = self.kept_windows(windows, cut_at, masks, vshape, ashape, sigmas,
                                 getattr(guider, "model_options", None), split_space)
        gen = memory = None
        if self.schedule is not None:
            gen = self.generation_state(windows, base_conds, latent_t, kept, shots, cut_at, gap_end, idle)
            if gen is not None and not split_space:
                memory = self.plan_memory(windows, base_conds, latent_t, gen["new_at"], shots, kept, gap_end)
        memory = memory or {}
        still_pixels = {}

        # Encode everything up front, before the DiT is loaded, one model at a time: first every plate piece
        # (video VAE), then every prompt (text encoder). Interleaving them made the two big models swap for
        # every piece. A window whose prompt includes memory (stills, voices) has to wait for the windows before it:
        # it is encoded right before it is sampled.
        text_cache = {}
        # A window with nothing to make needs neither.
        to_make = [(t0, tn) for t0, tn in windows if t0 not in idle]
        pieces = [(t0, tn, yi, xi) for t0, tn in to_make for yi, xi in tiles if t0 not in memory or not memory[t0].in_text]
        has_source = any(c.get(TEXT_SOURCE) is not None for lst in base_conds.values() for c in lst)
        stages = []
        if self.plate is not None and split_space:
            stages.append(("plate piece", False))
        if has_source:
            stages.append(("prompt", True))
        total_jobs = len(pieces) * len(stages)
        pbar = comfy.utils.ProgressBar(total_jobs) if total_jobs and len(pieces) > 1 else None
        done_jobs = 0
        for label, with_text in stages:
            for i, (t0, tn, yi, xi) in enumerate(pieces):
                comfy.model_management.throw_exception_if_processing_interrupted()
                if len(pieces) > 1:
                    logging.info("MiniMax H3 windows: encoding {} {}/{} (window {}/{}, tile {}/{})".format(
                        label, i + 1, len(pieces), windows.index((t0, tn)) + 1, len(windows),
                        tiles.index((yi, xi)) + 1, len(tiles)))
                piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None, xs[xi] if split_space else None,
                            lat_h, lat_w, self.crop_images, None, self.warned, text_cache, self.plate, gen, text=with_text)
                done_jobs += 1
                if pbar is not None:
                    pbar.update_absolute(done_jobs, total_jobs)
        if not stages:
            for t0, tn in to_make:
                for yi, xi in tiles:
                    piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None, xs[xi] if split_space else None,
                                lat_h, lat_w, self.crop_images, None, self.warned, text_cache, self.plate, gen)
        has_video = any(b.get("kind") in ("video", "video_audio")
                        for lst in base_conds.values() for c in lst for b in (c.get("minimax_refs") or []))
        if not to_make:
            note = ""
        elif any(k[0] != "plate" for k in text_cache):
            note = ", per-piece prompts"
        elif has_video:
            note = " (CLIP not routed through the node: every window reads the full-shot prompt)"
        else:
            note = " (no reference video: every window uses the same prompt, which is expected)"
        logging.info("MiniMax H3 windows: {} window(s) x {} tile(s), {} frames{}.".format(
            len(windows), len(tiles), frames_for_tokens(latent_t), note))
        if idle:
            logging.info("MiniMax H3 windows: {} of the {} windows hold only kept frames and are not sampled.".format(
                len(idle), len(windows)))
        if self.plate is not None and split_space:
            logging.info("MiniMax H3 windows: {} tile plate crop(s) encoded from the full-resolution plate.".format(
                sum(1 for k, v in text_cache.items() if k[0] == "plate" and v is not None)))

        done_t = done_a = 0
        good_t = good_a = 0  # end of what later windows may build on (done minus a skipped tail)
        key_lat = None       # keystone: window 1's first latent frame (strong: all of window 1)
        look_ref = None      # look lock: the look of the shot's first window
        prev_tiles = {}  # (yi, xi) -> (t0, raw tile output of the previous window), for tile_carry="own_tile"
        steps = sigmas.shape[-1] - 1
        try:
            for wi, (t0, tn) in enumerate(windows):
                a0 = 0 if t0 == 0 else min(audio_ticks(frames_for_tokens(t0)), audio_t)
                a1 = audio_t if wi == len(windows) - 1 else min(audio_t, a0 + audio_ticks(frames_for_tokens(tn)))
                carry_t = carry_s = 0
                c_a0 = c_a1 = a0
                cut = t0 in cut_at   # a new shot: nothing carried in, nothing crossfaded
                if self.carry_overlap and good_t > t0 and not cut:
                    carry_t = tokens_for_frames(frames_for_tokens(good_t - t0))
                    if self.carry_frames and self.carry_mode != "prefix":
                        # only the last carry_frames of the overlap, right before the window's new frames: fewer
                        # extra tokens (less memory); the whole overlap is still crossfaded
                        short = min(carry_t, tokens_for_frames(self.carry_frames))
                        carry_s, carry_t = carry_t - short, short
                win_v = torch.zeros(vshape[:2] + (tn,) + tuple(vshape[3:]), dtype=torch.float32)
                win_a = None
                weight = torch.zeros((1, 1, 1, lat_h, lat_w))
                sync = split_space and self.tile_sync
                prefix_mode = self.carry_mode == "prefix" and carry_t > 0
                own_carry = split_space and self.tile_carry == "own_tile" and not sync
                cur_tiles = {}
                sync_conds, sync_shapes = [], []
                for ti, (yi, xi) in enumerate(tiles):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    (y0, y1), (x0, x1) = ys[yi], xs[xi]
                    vs = (slice(None), slice(None), slice(t0, t0 + tn), slice(y0, y1), slice(x0, x1))
                    carry = None
                    if carry_t:
                        if own_carry and (yi, xi) in prev_tiles:
                            # continue this tile's own chain: its unblended frames from the previous window
                            p0, prv = prev_tiles[(yi, xi)]
                            c_lat = prv[:, :, t0 - p0 + carry_s:t0 - p0 + carry_s + carry_t].clone()
                        else:
                            c_lat = out_v[:, :, t0 + carry_s:t0 + carry_s + carry_t, y0:y1, x0:x1].clone()
                        fs = frames_for_tokens(carry_s)
                        carry = {"resolved_frame_index": fs, "latent": c_lat}
                        if carry_s == 0:
                            c_a0 = a0
                            c_a1 = a0 + min(good_a - a0, audio_ticks(frames_for_tokens(carry_t)))
                        else:
                            f_abs = frames_for_tokens(t0)
                            c_a0 = audio_ticks(f_abs + fs)
                            c_a1 = min(good_a, audio_ticks(f_abs + fs + frames_for_tokens(carry_t)))
                        if c_a1 > c_a0:
                            carry["audio_latent"] = out_a[..., c_a0:c_a1].clone()
                    prefix = None
                    if prefix_mode and carry is not None:
                        prefix = (carry["latent"], carry.get("audio_latent"), c_a0 - a0)
                        carry = None
                    if t0 not in idle:
                        mem = memory.get(t0)
                        if mem is not None:
                            self.fill_memory(mem, out_v, out_a, still_pixels)
                        guider.conds = piece_conds(base_conds, t0, t0 + tn, ys[yi] if split_space else None,
                                                   xs[xi] if split_space else None, lat_h, lat_w, self.crop_images,
                                                   carry, self.warned, text_cache, self.plate, gen, mem=mem)
                    shapes = [torch.Size(vshape[:2] + (tn, y1 - y0, x1 - x0)), torch.Size(tuple(ashape[:-1]) + (a1 - a0,))]
                    if sync:
                        sync_conds.append(guider.conds)
                        sync_shapes.append(shapes)
                        continue
                    p_noise = comfy.utils.pack_latents([noise_v[vs], noise_a[..., a0:a1]])[0]
                    p_lat = comfy.utils.pack_latents([lat_v[vs], lat_a[..., a0:a1]])[0]
                    p_mask = None
                    if masks is not None:
                        p_mask = comfy.utils.pack_latents([masks[0].expand(vshape)[vs], masks[1].expand(ashape)[..., a0:a1]])[0]
                    if prefix is not None:
                        p_lat, p_mask = self.prefix_window(
                            lat_v[vs], lat_a[..., a0:a1], masks[0].expand(vshape)[vs] if masks is not None else None,
                            masks[1].expand(ashape)[..., a0:a1] if masks is not None else None, *prefix,
                            guider.model_patcher.load_device, self.audio_fade_ticks)
                    show_key = self.keystone and prefix is not None and key_lat is not None and not split_space and t0 not in idle
                    if show_key:
                        key = self.keystone_frames(key_lat, carry_t)
                        self.key_state = self.keystone_state(guider, p_lat, shapes, key)
                    try:
                        if t0 in idle:
                            res = p_lat      # nothing to make: what the sampler would give back
                        else:
                            res = executor(p_noise, p_lat, sampler, sigmas, p_mask, None, disable_pbar, seed, latent_shapes=shapes)
                    finally:
                        used = (self.key_state or {}).get("used", 0)
                        self.key_state = None
                    if show_key:
                        logging.info("MiniMax H3 Long Generation: keystone ({}) shown to window {} from "
                                     "step {} ({} model call(s)).".format(
                                         "window 1's first frame" if key.shape[2] == 1 else
                                         "the first {} frames of window 1, strong".format(frames_for_tokens(key.shape[2])),
                                         wi + 1, self.keystone_step, used))
                    rv, ra = comfy.utils.unpack_latents(res, shapes)[:2]
                    rv = rv.float().cpu()
                    w = tile_weight(ys, xs, yi, xi).view(1, 1, 1, y1 - y0, x1 - x0)
                    if self.color_match and ti > 0:
                        # match the tile to what the finished tiles already put in the shared area
                        wr = weight[:, :, :, y0:y1, x0:x1]
                        sel = (wr[0, 0, 0] > 0)
                        if bool(sel.any()):
                            acc = (win_v[:, :, :, y0:y1, x0:x1] / wr.clamp(min=1e-6))
                            dc = dc_offset([(rv[..., sel].unsqueeze(-1), acc[..., sel].unsqueeze(-1))])
                            if dc is not None:
                                rv = rv - dc.view(1, -1, 1, 1, 1)
                    if own_carry:
                        cur_tiles[(yi, xi)] = (t0, rv)
                    win_v[:, :, :, y0:y1, x0:x1] += rv * w
                    weight[:, :, :, y0:y1, x0:x1] += w
                    if win_a is None:
                        # one soundtrack: the first tile's (averaging differently generated soundtracks blurs them)
                        win_a = ra.float().cpu()
                if sync:
                    vs = (slice(None), slice(None), slice(t0, t0 + tn))
                    shapes = [torch.Size(vshape[:2] + (tn, lat_h, lat_w)), torch.Size(tuple(ashape[:-1]) + (a1 - a0,))]
                    p_mask = None
                    if masks is not None:
                        p_mask = comfy.utils.pack_latents([masks[0].expand(vshape)[vs], masks[1].expand(ashape)[..., a0:a1]])[0]
                    p_lat = comfy.utils.pack_latents([lat_v[vs], lat_a[..., a0:a1]])[0]
                    if prefix_mode and carry_t:
                        # sync: the prefix is the agreed (blended) picture; each tile model call sees its crop of it
                        c_audio = out_a[..., c_a0:c_a1] if c_a1 > c_a0 else None
                        p_lat, p_mask = self.prefix_window(
                            lat_v[vs], lat_a[..., a0:a1], masks[0].expand(vshape)[vs] if masks is not None else None,
                            masks[1].expand(ashape)[..., a0:a1] if masks is not None else None,
                            out_v[:, :, t0:t0 + carry_t].clone(), c_audio, c_a0 - a0, guider.model_patcher.load_device,
                            self.audio_fade_ticks)
                    boxes = [(ys[yi][0], ys[yi][1], xs[xi][0], xs[xi][1]) for yi, xi in tiles]
                    if t0 in idle:
                        win_v, win_a = (x.float().cpu() for x in comfy.utils.unpack_latents(p_lat, shapes)[:2])
                    else:
                        win_v, win_a = self.sample_window_sync(
                            executor, guider, sync_conds, sync_shapes, boxes, [tile_weight(ys, xs, yi, xi) for yi, xi in tiles],
                            comfy.utils.pack_latents([noise_v[vs], noise_a[..., a0:a1]])[0],
                            p_lat, p_mask, shapes, sampler, sigmas, disable_pbar, seed)
                else:
                    win_v /= weight
                prev_tiles = cur_tiles
                if split_space and self.tile_audio == "keep_input":
                    win_a = lat_a[..., a0:a1].float().cpu()

                # the overlap that is crossfaded: up to the end of what may be built on; a skipped tail after it is
                # simply replaced by this window's frames
                ov_t = 0 if cut else max(0, min(good_t, t0 + tn) - t0)
                if self.look_lock:
                    if t0 == 0 or cut:
                        look_ref = h3_look.reference(win_v, t0)
                    else:
                        if self.user_frames(base_conds, masks[0].expand(vshape) if masks is not None else None,
                                            t0 + ov_t, t0 + tn):
                            note = "left alone: it holds a guide picture or clip of yours"
                        else:
                            win_v, note = h3_look.lock(win_v, t0, ov_t, look_ref, prefix_mode)
                        logging.info("MiniMax H3 Long Generation: look lock, window {}: {}.".format(wi + 1, note))
                if ov_t > 0 and self.color_match:
                    dc = dc_offset([(win_v[:, :, :ov_t], out_v[:, :, t0:t0 + ov_t])])
                    if dc is not None:
                        win_v = win_v - dc.view(1, -1, 1, 1, 1)
                if ov_t > 0:
                    fade = ease_in_out(ov_t).view(1, 1, -1, 1, 1)
                    out_v[:, :, t0:t0 + ov_t] = out_v[:, :, t0:t0 + ov_t] * (1 - fade) + win_v[:, :, :ov_t] * fade
                out_v[:, :, t0 + ov_t:t0 + tn] = win_v[:, :, ov_t:]
                ov_a = 0 if cut else max(0, min(good_a, a1) - a0)
                if ov_a > 0:
                    fade = ease_in_out(ov_a)
                    out_a[..., a0:a0 + ov_a] = out_a[..., a0:a0 + ov_a] * (1 - fade) + win_a[..., :ov_a] * fade
                out_a[..., a0 + ov_a:a1] = win_a[..., ov_a:]
                done_t, done_a = max(done_t, t0 + tn), max(done_a, a1)
                if self.keystone and (t0 == 0 and key_lat is None or cut):
                    key_lat = out_v[:, :, t0:t0 + (tn if self.keystone_strong else 1)].clone()   # each shot's own
                    if self.carry_mode != "prefix" or split_space:
                        logging.warning("MiniMax H3 Long Generation: keystone works with carry_mode = prefix (and no "
                                        "tiles); it is not used.")
                last = wi == len(windows) - 1
                good_t = done_t - (0 if last else skip)
                good_a = done_a if last else min(done_a, audio_ticks(frames_for_tokens(good_t)))
                if t0 in idle:
                    logging.info("MiniMax H3 windows: window {}/{} skipped (frames {}-{} are all kept, nothing to make).".format(
                        wi + 1, len(windows), frames_for_tokens(t0), frames_for_tokens(t0 + tn) - 1))
                else:
                    logging.info("MiniMax H3 windows: window {}/{} done (frames {}-{}, {} frames carried in){}.".format(
                        wi + 1, len(windows), frames_for_tokens(t0), frames_for_tokens(t0 + tn) - 1,
                        frames_for_tokens(carry_t) if carry_t else 0, memory_note()))
                if callback is not None:
                    model = guider.model_patcher.model
                    model.latent_shapes = latent_shapes
                    x0 = model.process_latent_in(comfy.utils.pack_latents([out_v, out_a])[0])
                    callback(min(steps - 1, (wi + 1) * steps // len(windows) - 1), x0, x0, steps)
        finally:
            guider.conds = base_conds
        return comfy.utils.pack_latents([out_v, out_a])[0]


class KeystoneWrapper:
    """APPLY_MODEL wrapper for the Long Generation keystone: while a window samples (holder.key_state set), from
    holder.keystone_step on the model sees the keystone in place of the window's first frame (strong: of most
    carried frames). Those are frozen (noise mask 0), so the sampler keeps the real ones and the result is unchanged there; only what the model looks at
    changes, pulling the window's look back to window 1's first frame."""

    def __init__(self, holder):
        self.holder = holder

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        st = self.holder.key_state
        shapes = kwargs.get("latent_shapes")
        if st is not None and shapes is not None and torch.is_tensor(x) and not getattr(x, "is_nested", False):
            step = current_step(t, transformer_options)
            if step is not None and step >= self.holder.keystone_step:
                import comfy.ldm.minimax.model as mm
                parts = comfy.utils.unpack_latents(x, shapes)
                v = parts[0].clone()
                # frozen rows hold aug * clean + (1 - aug) * noise: swap the clean part, keep the noise part
                aug = getattr(mm, "VISUAL_COND_TIMESTEP", 1.0)
                v[:, :, :st["key"].shape[2]] += (aug * (st["key"] - st["real"])).to(device=v.device, dtype=v.dtype)
                x = comfy.utils.pack_latents([v] + list(parts[1:]))[0]
                st["used"] = st.get("used", 0) + 1
        return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


KEYSTONE_KEY = "minimax_h3_keystone"


def apply(model, wrapper):
    m = model.clone()
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, wrapper)
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEYSTONE_KEY)
    if getattr(wrapper, "keystone", False):
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEYSTONE_KEY, KeystoneWrapper(wrapper))
    return m


def recording_clip(clip, record_all=False):
    """A CLIP clone that records the prompt and reference items it encodes into the conditioning,
    so the windows patch can re-encode the prompt per window / tile.
    record_all (Long Generation node): also record Image to Video prompts and Reference to Video prompts without references."""
    c = clip.clone()
    pending = {}

    def tokenize(text, return_word_ids=False, **kwargs):
        tokens = clip.tokenize(text, return_word_ids=return_word_ids, **kwargs)
        items = kwargs.get("minimax_ref_items")
        if items:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": list(items)})
        elif record_all and "minimax_ref_items" in kwargs:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": []})
        elif record_all and "images" in kwargs:
            pending[id(tokens)] = (tokens, {"clip": clip, "text": text, "items": [], "images": list(kwargs.get("images") or [])})
        return tokens

    def encode_from_tokens_scheduled(tokens, *args, **kwargs):
        cond = clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)
        entry = pending.pop(id(tokens), None)
        if entry is not None and entry[0] is tokens:
            cond = [[t[0], dict(t[1], **{TEXT_SOURCE: entry[1]})] for t in cond]
        return cond

    c.tokenize = tokenize
    c.encode_from_tokens_scheduled = encode_from_tokens_scheduled
    return c
