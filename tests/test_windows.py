"""Minimax H3 V2V Temporal Window & Spatial Tiles against ComfyUI's real H3 conditioning, model and samplers (CPU, tiny random DiT).

    python custom_nodes/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles/tests/test_windows.py [--gpu]   (from the ComfyUI root)
"""

import copy
import json
import math
import importlib
import os
import sys
import tempfile
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
import comfy.options
comfy.options.enable_args_parsing()
# CPU by default. Add --gpu to run every test on the GPU instead (catches GPU/CPU mix-ups that a
# CPU-only run cannot see, like the prefix mask bug fixed in 1.6.1).
GPU = "--gpu" in sys.argv[1:]
sys.argv = [sys.argv[0]] + ([] if GPU else ["--cpu"])
import comfy.cli_args  # noqa: E402

import torch  # noqa: E402
import safetensors.torch  # noqa: E402

import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy_extras.nodes_minimax_h3 as h3  # noqa: E402
import nodes  # noqa: E402
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced  # noqa: E402
from comfy.ldm.minimax.model import MiniMaxH3Model  # noqa: E402

PACK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(PACK))
pack = importlib.import_module(os.path.basename(PACK))
hw = importlib.import_module(os.path.basename(PACK) + ".h3_windows")
hg = importlib.import_module(os.path.basename(PACK) + ".h3_guides")
hm = importlib.import_module(os.path.basename(PACK) + ".h3_memory")
hl = importlib.import_module(os.path.basename(PACK) + ".h3_look")
pack_ext = importlib.import_module(os.path.basename(PACK) + ".h3_extend")
htl = importlib.import_module(os.path.basename(PACK) + ".h3_timeline")

TEXT_DIM = 64
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + detail if detail else ""))
    if not ok:
        FAILS.append(name)


def tiny_model(path):
    torch.manual_seed(0)
    m = MiniMaxH3Model(hidden_size=256, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2,
                       attention_head_dim=128, ffn_hidden_size=512, text_dim=TEXT_DIM,
                       timestep_input_dim=256, time_embed_hidden_size=256, time_embed_dim=128,
                       operations=comfy.ops.disable_weight_init)
    sd = {}
    for k, v in m.state_dict().items():
        if k.endswith("rope.inv_freq"):
            sd[k] = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16.0))
        elif "norm" in k and k.endswith("weight"):
            sd[k] = torch.ones_like(v, dtype=torch.float32)
        else:
            sd[k] = torch.randn(v.shape, dtype=torch.float32) * 0.05
    safetensors.torch.save_file(sd, path)
    return comfy.sd.load_diffusion_model(path)


class FakeClip:
    """Deterministic Qwen stand-in that records what each encode is shown."""

    def __init__(self, log=None):
        self.log = log if log is not None else []

    def clone(self):
        return FakeClip(self.log)

    def tokenize(self, text, return_word_ids=False, minimax_ref_items=None, images=None):
        return {"items": minimax_ref_items or []}

    def encode_from_tokens_scheduled(self, tokens):
        items = tokens["items"]
        self.log.append(items)
        key = sum(float(it["data"].float().mean()) * (i + 1) for i, it in enumerate(items) if "data" in it)
        g = torch.Generator().manual_seed(int(abs(key) * 1e6) % (2 ** 31))
        n = 8 + sum(1 + it["data"].shape[0] if "data" in it else 1 for it in items)
        return [[torch.randn(1, n, TEXT_DIM, generator=g), {"minimax_token_tags": torch.ones(1, n, dtype=torch.long)}]]


class FakeAudioVAE:
    audio_sample_rate = 32000

    def encode(self, wave):  # [1, L, C] -> [1, 32, 2, T] at 40 Hz, deterministic from the content
        t = max(1, wave.shape[1] * 40 // self.audio_sample_rate)
        g = torch.Generator().manual_seed(int(abs(float(wave.float().sum())) * 1e3) % (2 ** 31))
        return torch.randn(1, 32, 2, t, generator=g)


class FakeVAE:
    def encode(self, frames):
        t = 1 if frames.shape[0] == 1 else h3.video_latent_t(frames.shape[0])
        g = torch.Generator().manual_seed(int(float(frames.float().mean()) * 1e6) % (2 ** 31))
        return torch.randn(1, 24, t, frames.shape[1] // 16, frames.shape[2] // 16, generator=g)

    def decode(self, z):
        n = 1 if z.shape[2] == 1 else hw.frames_for_tokens(z.shape[2])
        g = torch.Generator().manual_seed(int(abs(float(z.float().mean())) * 1e6) % (2 ** 31))
        return torch.rand(1, n, z.shape[-2] * 16, z.shape[-1] * 16, 3, generator=g)


def conditioning(clip, plate, ref, W, H, N, guide=True):
    pos, lat = h3.MiniMaxH3ReferenceToVideo.execute(clip, "p", W, H, N, "match", FakeVAE(), None,
                                                     {"ref_image_1": ref}, {"ref_video_1": plate}, None, None).result
    if guide:
        pos = h3.MiniMaxH3AddGuide.execute(pos, lat, 0, vae=FakeVAE(), image=ref).result[0]
    return pos, lat


def run(model, pos, lat, sigmas, seed=3):
    g = Guider_Basic(model)
    g.set_conds(pos)
    return SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), g, comfy.samplers.sampler_object("euler"), sigmas, lat).result


def patch(model, clip, frames=124, overlap=22, tiles=False, tw=960, th=544, tov=256, short_final=False, min_final=22,
          tile_audio="generate_once", color_match=False, tile_carry="own_tile", plate=None, vae=None, plate_scale=1.0,
          tile_mode="tile_size", across=2, down=2, carry_frames=None):
    return pack.MiniMaxH3TemporalWindow.execute(
        model=model, temporal_windows=frames > 0, window_frames=max(frames, 22), overlap_frames=overlap,
        short_final_window=short_final, min_final_window_frames=min_final, carry_overlap=True,
        carry_frames=overlap if carry_frames is None else carry_frames, 
        spatial_tiles=tiles, tile_mode=tile_mode, tile_width=tw, tile_height=th, tiles_across=across, tiles_down=down,
        tile_overlap=tov, tile_carry=tile_carry, tile_audio=tile_audio, crop_ref_images_per_tile=True,
        color_match=color_match, plate_scale=plate_scale, clip=clip, plate=plate, vae=vae).result


def patch2(model, clip, frames=124, carry_mode="prefix", carry_prefix=22, overlap=22, tiles=False, tw=960, th=544, tov=256,
           tile_carry="sync", tile_audio="generate_once", short_final=False, min_final=22, color_match=False):
    return pack.MiniMaxH3V2V.execute(
        model=model, temporal_windows=frames > 0, window_frames=max(frames, 22), short_final_window=short_final,
        min_final_window_frames=min_final, carry_mode=carry_mode, carry_prefix_frames=carry_prefix, overlap_frames=overlap,
        spatial_tiles=tiles, plate_scale=1.0, tile_carry=tile_carry, tile_audio=tile_audio, tile_mode="tile_size",
        tile_width=tw, tile_height=th, tiles_across=2, tiles_down=2, tile_overlap=tov, crop_ref_images_per_tile=True,
        color_match=color_match, clip=clip).result


def test_plans():
    for frames in (124, 209, 362, 719):
        T = h3.temporal_shape(frames)[1]
        w = hw.plan_windows(T, 124, 22)
        ok = w[0][0] == 0 and w[-1][0] + w[-1][1] == T
        ok &= all(s % 5 == 0 and (n - 2) % 5 == 0 for s, n in w)
        ok &= all(w[i][0] + w[i][1] - w[i + 1][0] >= hw.tokens_for_frames(22) for i in range(len(w) - 1))
        check("window plan {} frames -> {}".format(frames, [(hw.frames_for_tokens(s), hw.frames_for_tokens(n)) for s, n in w]), ok)


def test_switch_off_is_native(model):
    W, H, N = 384, 256, 209
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 1)
    pos, lat = conditioning(FakeClip(), plate, ref, W, H, N)
    native = run(model, pos, lat, sigmas)[0]["samples"].unbind()
    m, c = patch(model, FakeClip(), frames=0)
    pos2, lat2 = conditioning(c, plate, ref, W, H, N)
    mine = run(m, pos2, lat2, sigmas)[0]["samples"].unbind()
    check("temporal_windows off: whole length in one native pass", torch.equal(native[0], mine[0]) and torch.equal(native[1], mine[1]))


def test_short_final_window_plan():
    T = h3.temporal_shape(362)[1]
    F = hw.frames_for_tokens
    full = hw.plan_windows(T, 243, 22)
    short = hw.plan_windows(T, 243, 22, 22)
    check("default: final window pulled back to full length {}".format([(F(s), F(n)) for s, n in full]), F(full[-1][1]) == 243)
    check("short final window keeps its natural length {}".format([(F(s), F(n)) for s, n in short]),
          F(short[-1][1]) == 141 and short[-1][0] + short[-1][1] == T)
    T2 = h3.temporal_shape(719)[1]
    w = hw.plan_windows(T2, 192, 22, 124)
    check("short tail below the minimum is pulled back only to the minimum {}".format([(F(s), F(n)) for s, n in w]),
          F(w[-1][1]) == 124 and w[-1][0] + w[-1][1] == T2)
    ok = True
    for frames in (124, 209, 362, 400, 719):
        Tn = h3.temporal_shape(frames)[1]
        for mn in (5, 22, 39, 56):
            ws = hw.plan_windows(Tn, 124, 22, mn)
            ok &= ws[0][0] == 0 and ws[-1][0] + ws[-1][1] == Tn and all(s % 5 == 0 and (n - 2) % 5 == 0 for s, n in ws)
            ok &= all(ws[i][0] + ws[i][1] > ws[i + 1][0] for i in range(len(ws) - 1))
            ok &= F(ws[-1][1]) >= min(mn, 124)
    check("every plan with a short final window is valid, overlapping and covers the shot", bool(ok))


def test_short_final_window_sampling(model):
    W, H, N = 384, 256, 260
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    m, c = patch(model, FakeClip(), frames=124, overlap=22, short_final=True, min_final=5)
    pos, lat = conditioning(c, plate, ref, W, H, N)
    T = lat["samples"].unbind()[0].shape[2]
    wins = hw.plan_windows(T, 124, 22, 5)
    lengths = []
    orig = comfy.samplers.CFGGuider.inner_sample

    def rec(self, *a, **k):
        lengths.append(k["latent_shapes"][0][2])
        return orig(self, *a, **k)
    comfy.samplers.CFGGuider.inner_sample = rec
    try:
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 1)
        out = run(m, pos, lat, sigmas)[0]["samples"].unbind()
    finally:
        comfy.samplers.CFGGuider.inner_sample = orig
    check("sampling with a short final window ({} frames) covers the shot".format(hw.frames_for_tokens(wins[-1][1])),
          lengths == [n for _, n in wins] and wins[-1][1] < hw.tokens_for_frames(124)
          and out[0].shape == lat["samples"].unbind()[0].shape and bool(torch.isfinite(out[0]).all()))


def test_one_window_is_native(model):
    W, H, N = 384, 256, 56
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
    pos, lat = conditioning(FakeClip(), plate, ref, W, H, N)
    native = run(model, pos, lat, sigmas)[0]["samples"].unbind()
    m, c = patch(model, FakeClip())
    pos2, lat2 = conditioning(c, plate, ref, W, H, N)
    mine = run(m, pos2, lat2, sigmas)[0]["samples"].unbind()
    check("one window, no tiles: bit-identical to native", torch.equal(native[0], mine[0]) and torch.equal(native[1], mine[1]))


def test_windows(model):
    W, H, N = 384, 256, 209
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    log = []
    m, c = patch(model, FakeClip(log), frames=56, overlap=22)
    pos, lat = conditioning(c, plate, ref, W, H, N)
    T = lat["samples"].unbind()[0].shape[2]
    wins = hw.plan_windows(T, 56, 22)

    pieces = []
    orig = comfy.samplers.CFGGuider.inner_sample

    def rec(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        pos_c = self.conds["positive"][0]
        pieces.append({"shapes": latent_shapes, "refs": pos_c.get("minimax_refs"),
                       "kfs": pos_c.get("minimax_keyframes") or [], "ctx_len": pos_c["cross_attn"].shape[1]})
        out = orig(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        pieces[-1]["out"] = comfy.utils.unpack_latents(out.cpu(), latent_shapes)
        return out
    comfy.samplers.CFGGuider.inner_sample = rec
    try:
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
        out, denoised = run(m, pos, lat, sigmas)
    finally:
        comfy.samplers.CFGGuider.inner_sample = orig
    v, a = out["samples"].unbind()
    check("{} windows sampled one after another, output covers all {} frames".format(len(wins), N),
          len(pieces) == len(wins) and v.shape == lat["samples"].unbind()[0].shape and bool(torch.isfinite(v).all()))
    check("denoised_output is the full latent", tuple(denoised["samples"].unbind()[0].shape) == tuple(v.shape))

    full_ref = pos[0][1]["minimax_refs"][1]["latent"]
    ok_ref = ok_guide = ok_carry = True
    for k, (t0, tn) in enumerate(wins):
        p = pieces[k]
        ok_ref &= p["shapes"][0][2] == tn and torch.equal(p["refs"][1]["latent"], full_ref[:, :, t0:t0 + tn])
        user = [kf for kf in p["kfs"] if kf["latent"].shape[2] == 1]
        ok_guide &= (len(user) == 1) if k == 0 else (len(user) == 0)
        if k > 0:
            carry = [kf for kf in p["kfs"] if kf["latent"].shape[2] > 1]
            p0, pn = wins[k - 1]
            ok_carry &= len(carry) == 1 and carry[0]["resolved_frame_index"] == 0 and carry[0]["latent"].shape[2] == p0 + pn - t0
            ok_carry &= carry[0].get("audio_latent") is not None
            head_end = max([s + n for s, n in wins[:k - 1]], default=0)
            if t0 >= head_end:  # window k-1's tail is its own, un-crossfaded output
                prev = pieces[k - 1]["out"][0][:, :, t0 - p0:t0 - p0 + carry[0]["latent"].shape[2]]
                ok_carry &= torch.allclose(carry[0]["latent"], prev, atol=1e-5)
    check("each window's <Video 1> latents are its slice of the plate", bool(ok_ref))
    check("the frame-0 guide only lands in window 1", bool(ok_guide))
    check("window k starts from window k-1's finished overlap (video + audio)", bool(ok_carry))

    # per-window prompt: Qwen sees only that window of <Video 1>, timestamps from 0
    window_logs = log[1:]
    full_vid = next(it for it in log[0] if it["type"] == "video")
    ok = len(window_logs) == len(wins)
    for items, (t0, tn) in zip(window_logs, wins):
        vid = next(it for it in items if it["type"] == "video")
        f0, fn = hw.frames_for_tokens(t0), hw.frames_for_tokens(tn)
        keep = [i for i, ts in enumerate(full_vid["timestamps"]) if f0 / 24 <= ts < (f0 + fn) / 24]
        ok &= torch.equal(vid["data"], full_vid["data"][keep])
        ok &= vid["timestamps"] == [full_vid["timestamps"][i] - full_vid["timestamps"][keep[0]] for i in keep]
    check("prompt re-encoded per window: Qwen sees only the window's frames of <Video 1>, timestamps from 0", bool(ok),
          "{} encodes".format(len(window_logs)))
    check("each window ran with its own prompt encoding", len({p["ctx_len"] for p in pieces}) >= 1 and len(pieces) == len(window_logs))


def test_ksampler(model):
    W, H, N = 384, 256, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    m, c = patch(model, FakeClip(), frames=56, overlap=22)
    pos, lat = conditioning(c, plate, ref, W, H, N)
    out = nodes.common_ksampler(m, 1, 2, 1.0, "euler", "simple", pos, pos, lat)[0]["samples"].unbind()
    check("works through KSampler too", out[0].shape == lat["samples"].unbind()[0].shape and bool(torch.isfinite(out[0]).all()))


def test_stage2_tiles(model):
    W, H, N = 640, 384, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    log = []
    m, c = patch(model, FakeClip(log), frames=56, overlap=22, tiles=True, tw=384, th=224, tov=96)
    pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
    v, a = lat["samples"].unbind()
    lat = {"samples": comfy.nested_tensor.NestedTensor((torch.randn_like(v), torch.randn_like(a)))}
    T = v.shape[2]
    wins = hw.plan_windows(T, 56, 22)
    ys, xs = hw.plan_tiles(H // 16, 224 // 16, 96 // 16), hw.plan_tiles(W // 16, 384 // 16, 96 // 16)
    sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 4)[2:]
    out = run(m, pos, lat, sigmas)[0]["samples"].unbind()
    n_pieces = len(wins) * len(ys) * len(xs)
    check("stage 2: {} windows x {} tiles, partial sigmas, full-size output".format(len(wins), len(ys) * len(xs)),
          out[0].shape == v.shape and bool(torch.isfinite(out[0]).all()))
    crops = [next(it for it in items if it["type"] == "video")["data"].shape[1:3] for items in log[1:]]
    check("per-tile prompt sees the tile's crop of <Video 1>", len(crops) == n_pieces and all(h < H and w < W for h, w in crops), str(sorted(set(crops))))


def test_guide_helpers():
    F = hw.frames_for_tokens
    # a 22-frame guide clip (7 latents) at frame 39 crosses the end of a 56-frame window
    clip = torch.randn(1, 24, 7, 4, 6)
    audio = torch.randn(1, 32, 2, hw.audio_ticks(22))
    kfs = [{"resolved_frame_index": 39, "latent": clip, "audio_latent": audio, "strength": 1.0}]
    out = hw.window_keyframes(kfs, 0, hw.tokens_for_frames(56), set())
    vid = [k for k in out if k.get("latent") is not None]
    aud = [k for k in out if k.get("latent") is None]
    ok = len(vid) == 1 and vid[0]["resolved_frame_index"] == 39 and torch.equal(vid[0]["latent"], clip[:, :, :5]) and vid[0].get("strength") == 1.0
    ok &= len(aud) == 1 and aud[0]["audio_latent"].shape[-1] >= 1
    ok &= aud[0]["resolved_frame_index"] * hw.FRAME_RESCALE + aud[0]["audio_latent"].shape[-1] <= hw.audio_ticks(56) + 1
    check("a guide clip crossing the window edge keeps its 17-frame chunk inside (video) and its audio inside", bool(ok))
    # next window starts at frame 51 (latent 15): only the clip's second chunk (frames 56-60) is inside
    out = hw.window_keyframes(kfs, 15, 15 + hw.tokens_for_frames(56), set())
    vid = [k for k in out if k.get("latent") is not None]
    ok = len(vid) == 1 and vid[0]["resolved_frame_index"] == 56 - F(15) and torch.equal(vid[0]["latent"], clip[:, :, 5:])
    check("the next window keeps the clip's later chunk, re-timed", bool(ok))
    r = hw.resize_keyframes([{"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 8, 12)}, {"resolved_frame_index": 0, "audio_latent": audio}], 16, 24, set())
    check("guide latents at another resolution are resized to the canvas", tuple(r[0]["latent"].shape) == (1, 24, 1, 16, 24) and "latent" not in r[1])
    a, b = torch.randn(1, 24, 2, 8, 8), torch.randn(1, 24, 2, 8, 8)
    dc = hw.dc_offset([(a + 1.0, a)])
    check("colour match offset is clamped", dc is not None and bool(torch.allclose(dc, torch.full((24,), hw.COLOR_CLAMP))))


def sample_pieces(m, pos, lat, sigmas):
    pieces = []
    orig = comfy.samplers.CFGGuider.inner_sample

    def rec(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        piece = {"shapes": latent_shapes, "lat": comfy.utils.unpack_latents(latent_image.cpu(), latent_shapes),
                 "mask": comfy.utils.unpack_latents(denoise_mask.cpu(), latent_shapes) if denoise_mask is not None else None}
        out = orig(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        piece["out"] = comfy.utils.unpack_latents(out.cpu(), latent_shapes)
        pieces.append(piece)
        return out
    comfy.samplers.CFGGuider.inner_sample = rec
    try:
        out = run(m, pos, lat, sigmas)[0]["samples"].unbind()
    finally:
        comfy.samplers.CFGGuider.inner_sample = orig
    return out, pieces


def test_tile_audio(model):
    W, H, N = 640, 384, 56
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    tw, th, tov = 384, 224, 96
    ys, xs = hw.plan_tiles(H // 16, th // 16, tov // 16), hw.plan_tiles(W // 16, tw // 16, tov // 16)
    for mode in ("generate_once", "keep_input"):
        m, c = patch(model, FakeClip(), frames=56, overlap=22, tiles=True, tw=tw, th=th, tov=tov, tile_audio=mode, color_match=True)
        pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
        v, a = lat["samples"].unbind()
        lat = {"samples": comfy.nested_tensor.NestedTensor((torch.randn_like(v), torch.randn_like(a)))}
        a_in = lat["samples"].unbind()[1]
        sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 4)[1:]
        out, pieces = sample_pieces(m, pos, lat, sigmas)
        ok = len(pieces) == len(ys) * len(xs) and bool(torch.isfinite(out[0]).all()) and out[0].shape == v.shape
        ok &= all(p["mask"] is None for p in pieces)
        check("tiles ({}): independent tiles, no masks, finished output".format(mode), bool(ok))
        if mode == "generate_once":
            check("tiles: soundtrack is the first tile's", torch.allclose(out[1], pieces[0]["out"][1], atol=1e-5))
        else:
            check("tiles: keep_input outputs the incoming audio", torch.allclose(out[1], a_in, atol=1e-4))


def test_tile_carry(model):
    W, H, N = 640, 384, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    tw, th, tov = 384, 224, 96
    ys, xs = hw.plan_tiles(H // 16, th // 16, tov // 16), hw.plan_tiles(W // 16, tw // 16, tov // 16)
    tiles = [(yi, xi) for yi in range(len(ys)) for xi in range(len(xs))]
    for mode in ("own_tile", "blended"):
        m, c = patch(model, FakeClip(), frames=73, overlap=22, tiles=True, tw=tw, th=th, tov=tov, tile_carry=mode)
        pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
        carries = []
        orig_pc = hw.piece_conds

        def spy(conds, k0, k1, ys_, xs_, *a, **kw):
            if a[3] is not None:
                carries.append((k0, ys_, xs_, a[3]["latent"].clone()))
            return orig_pc(conds, k0, k1, ys_, xs_, *a, **kw)
        hw.piece_conds = spy
        try:
            sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 3)
            out, pieces = sample_pieces(m, pos, lat, sigmas)
        finally:
            hw.piece_conds = orig_pc
        windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 73, 22)
        n = len(tiles)
        ok = len(windows) >= 2 and len(carries) == n * (len(windows) - 1) and len(pieces) == n * len(windows)
        own_match = blended_diff = True
        for j, (k0, ys_, xs_, c_lat) in enumerate(carries):
            ti = j % n
            w_prev = j // n
            p0 = windows[w_prev][0]
            raw = pieces[w_prev * n + ti]["out"][0][:, :, k0 - p0:k0 - p0 + c_lat.shape[2]].float()
            own_match &= torch.allclose(c_lat, raw, atol=1e-5)
        if mode == "own_tile":
            check("tile_carry own_tile: each tile continues from its own unblended frames ({} windows x {} tiles)".format(len(windows), n), bool(ok and own_match))
        else:
            check("tile_carry blended: tiles continue from the blended picture (1.0.6 behaviour)", bool(ok and not own_match))


def test_exact_crop():
    lat_h, lat_w = 96, 168           # 2688x1536 canvas
    rh, rw = 48, 84                  # 1344x768 plate
    yy = (torch.arange(rh, dtype=torch.float32) + 0.5) / rh
    xx = (torch.arange(rw, dtype=torch.float32) + 0.5) / rw
    ramp = (yy.view(-1, 1) * 3 + xx.view(1, -1) * 5).expand(1, 24, 3, rh, rw).contiguous()
    worst_new = worst_old = 0.0
    for ys in hw.plan_tiles(lat_h, 34, 16):
        for xs in hw.plan_tiles(lat_w, 60, 16):
            out = hw.exact_crop(ramp, ys, xs, lat_h, lat_w)
            oh, ow = out.shape[-2:]
            ty = (ys[0] + (torch.arange(oh) + 0.5) * (ys[1] - ys[0]) / oh) / lat_h
            tx = (xs[0] + (torch.arange(ow) + 0.5) * (xs[1] - xs[0]) / ow) / lat_w
            want = ty.view(-1, 1) * 3 + tx.view(1, -1) * 5
            worst_new = max(worst_new, float((out[0, 0, 0] - want).abs()[1:-1, 1:-1].max()))
            ry0, ry1, rx0, rx1 = hw.crop_box(ys, xs, lat_h, lat_w, rh, rw)
            old = ramp[0, 0, 0, ry0:ry1, rx0:rx1]
            ty = (ys[0] + (torch.arange(ry1 - ry0) + 0.5) * (ys[1] - ys[0]) / (ry1 - ry0)) / lat_h
            tx = (xs[0] + (torch.arange(rx1 - rx0) + 0.5) * (xs[1] - xs[0]) / (rx1 - rx0)) / lat_w
            worst_old = max(worst_old, float((old - (ty.view(-1, 1) * 3 + tx.view(1, -1) * 5)).abs().max()))
    check("exact tile crop on a smaller plate grid lands where the tile is (error {:.3f}, old rounded crop {:.3f})".format(worst_new, worst_old),
          worst_new < 0.02 and worst_old > 10 * worst_new)
    same = torch.randn(1, 24, 3, 48, 84)
    check("exact tile crop on the same grid is a plain slice (stage 1 unchanged)",
          torch.equal(hw.exact_crop(same, (14, 48), (24, 84), 48, 84), same[..., 14:48, 24:84]))


def test_full_res_plate(model):
    W, H, N = 640, 384, 124
    torch.manual_seed(7)
    plate = torch.rand(N, H, W, 3)
    plate2x = torch.nn.functional.interpolate(plate.movedim(-1, 1), scale_factor=2, mode="bilinear").movedim(1, -1)
    ref = torch.rand(1, H, W, 3)
    tw, th, tov = 384, 224, 96
    ys, xs = hw.plan_tiles(H // 16, th // 16, tov // 16), hw.plan_tiles(W // 16, tw // 16, tov // 16)
    m, c = patch(model, FakeClip(), frames=73, overlap=22, tiles=True, tw=tw, th=th, tov=tov, plate=plate2x, vae=FakeVAE())
    pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
    seen = []
    orig_pc = hw.piece_conds

    def spy(conds, k0, k1, ys_, xs_, *a, **kw):
        out = orig_pc(conds, k0, k1, ys_, xs_, *a, **kw)
        vid = [b for b in out["positive"][0]["minimax_refs"] if b["kind"] in ("video", "video_audio")][0]
        seen.append((k0, k1, ys_, xs_, vid))
        return out
    hw.piece_conds = spy
    try:
        sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 3)[1:]
        out, pieces = sample_pieces(m, pos, lat, sigmas)
    finally:
        hw.piece_conds = orig_pc
    ok = len(pieces) > 0 and bool(torch.isfinite(out[0]).all())
    ok_shape = all(v["latent"].shape[-2:] == (y[1] - y[0], x[1] - x[0]) and v["latent"].shape[2] == v["latent_t"]
                   for k0, k1, y, x, v in seen)
    k0, k1, y, x, v = seen[0]
    f0 = hw.frames_for_tokens(k0)
    crop = plate2x[f0:f0 + hw.frames_for_tokens(v["latent_t"]), y[0] * 32:y[1] * 32, x[0] * 32:x[1] * 32]
    pix = comfy.utils.common_upscale(crop.movedim(-1, 1), (x[1] - x[0]) * 16, (y[1] - y[0]) * 16, "lanczos", "disabled").movedim(1, -1)
    ok_px = torch.equal(v["latent"], FakeVAE().encode(pix))
    check("full-res plate: every tile's <Video 1> is encoded from its exact crop of the plate ({} pieces sampled)".format(len(pieces)),
          bool(ok and ok_shape and ok_px))

    # encoding order: every plate piece (VAE) first, then every prompt (text encoder) - no model ping-pong
    order = []
    o_pl, o_pt = hw.plate_latent, hw.piece_text
    hw.plate_latent = lambda *a, **k: (order.append("vae"), o_pl(*a, **k))[1]
    hw.piece_text = lambda *a, **k: (order.append("text"), o_pt(*a, **k))[1]
    try:
        m, c = patch(model, FakeClip(), frames=73, overlap=22, tiles=True, tw=tw, th=th, tov=tov, plate=plate2x, vae=FakeVAE())
        pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
        run(m, pos, lat, sigmas)
    finally:
        hw.plate_latent, hw.piece_text = o_pl, o_pt
    n_v, n_t = order.count("vae"), order.count("text")
    check("encoding order: all {} plate pieces, then all {} prompts (one model switch, not one per piece)".format(n_v, n_t),
          n_v > 1 and n_t > 1 and order == ["vae"] * n_v + ["text"] * n_t)

    m, c = patch(model, FakeClip(), frames=73, overlap=22, tiles=True, tw=tw, th=th, tov=tov, plate=plate2x, vae=FakeVAE(), plate_scale=0.5)
    pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
    seen.clear()
    hw.piece_conds = spy
    try:
        out, pieces = sample_pieces(m, pos, lat, sigmas)
    finally:
        hw.piece_conds = orig_pc
    ok = bool(torch.isfinite(out[0]).all()) and len(seen) > 0
    ok &= all(abs(v["latent"].shape[-2] - (y[1] - y[0]) / 2) <= 1 and abs(v["latent"].shape[-1] - (x[1] - x[0]) / 2) <= 1
              for k0, k1, y, x, v in seen)
    check("plate_scale 0.5: each tile's plate piece is half the tile size (a quarter of the reference tokens)", ok)


class GenClip:
    """Text-aware Qwen stand-in for the Long Generation node: records the text and images of every encode."""

    def __init__(self, log=None):
        self.log = log if log is not None else []

    def clone(self):
        return GenClip(self.log)

    def tokenize(self, text, return_word_ids=False, minimax_ref_items=None, images=None):
        return {"text": text, "images": list(images or []), "items": minimax_ref_items or []}

    def encode_from_tokens_scheduled(self, tokens):
        self.log.append((tokens["text"], tokens["images"], tokens["items"]))
        key = sum(ord(ch) for ch in tokens["text"]) + sum(float(im.mean()) for im in tokens["images"])
        g = torch.Generator().manual_seed(int(key * 1000) % (2 ** 31))
        n = 8 + 2 * len(tokens["images"])
        return [[torch.randn(1, n, TEXT_DIM, generator=g), {"minimax_token_tags": torch.ones(1, n, dtype=torch.long)}]]


def new_froms(windows):
    """Second where each window's new frames start (after the frames earlier windows already made)."""
    out, done = [], 0
    for t0, tn in windows:
        f0 = hw.frames_for_tokens(t0)
        out.append(max(f0, hw.frames_for_tokens(done)) / 24)
        done = max(done, t0 + tn)
    return out


def test_schedule_parsing():
    e = hw.parse_schedule("0s: a man walks in\n6s: he sits down\nslowly\n# note\n[12.5s-15s] he stands up")
    ok = e == [(0.0, None, "a man walks in"), (6.0, None, "he sits down\nslowly"), (12.5, 15.0, "he stands up")]
    ok &= hw.parse_schedule("just one prompt") == [(0.0, None, "just one prompt")] and hw.parse_schedule("  ") == []
    lines = hw.window_timeline(e, 4.0, 9.2)
    ok &= lines == ["[0s-2s] a man walks in", "[2s-5.2s] he sits down\nslowly"]
    ok &= hw.window_timeline(e, 12.0, 17.2) == ["[0s-0.5s] he sits down\nslowly", "[0.5s-3s] he stands up"]
    # every action inside the window is listed, even one starting near its end
    ok &= hw.window_timeline(e, 0.0, 6.5) == ["[0s-6s] a man walks in", "[6s-6.5s] he sits down\nslowly"]
    # actions that started before the window's new frames were already done: left out
    ok &= hw.window_timeline(e, 4.0, 9.2, new_from=5.5) == ["[2s-5.2s] he sits down\nslowly"]
    ok &= hw.window_timeline(e, 4.0, 9.2, new_from=6.5) == []
    ok &= hw.window_timeline(e, 12.0, 17.2, new_from=12.0) == ["[0s-0.5s] he sits down\nslowly", "[0.5s-3s] he stands up"]
    scene, tl = hw.split_timeline("Snowy street look.\n\nTimeline:\n[0s-1s] walks\n[1s-2.5s] stops\n\nAudio: wind.")
    ok &= scene == "Snowy street look.\n\nAudio: wind." and tl == [(0.0, 1.0, "walks"), (1.0, 2.5, "stops")]
    check("prompt schedule: '6s:' and '[6s-10s]' lines, re-timed per window, every action inside a window listed; "
          "actions already started before a window's new frames left out; a Timeline in the prompt is found", ok)


def test_long_generation(model):
    W, H, N = 384, 256, 175
    first, last = torch.full((1, H, W, 3), 0.2), torch.full((1, H, W, 3), 0.8)
    sched = "0s: walks in\n2s: sits down\n4.5s: looks out"
    entries = hw.parse_schedule(sched)
    for policy in ("own_window", "all_windows"):
        log = []
        m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule=sched, continuous_shot=True, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="carry_frames", carry_prefix_frames=22, overlap_frames=22, first_last_images=policy, clip=GenClip(log)).result
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A snowy street at dusk.", W, H, N, first_frame=first, last_frame=last).result[:2]
        n0 = len(log)
        sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
        out = run(m, pos, lat, sigmas)[0]["samples"].unbind()
        lat_t = lat["samples"].unbind()[0].shape[2]
        windows = hw.plan_windows(lat_t, 56, 22)
        enc = log[n0:]
        total = hw.frames_for_tokens(lat_t)
        ok = len(windows) >= 3 and len(enc) == len(windows) and bool(torch.isfinite(out[0]).all())
        nf = new_froms(windows)
        told = []
        for k, (t0, tn) in enumerate(windows):
            f0, f1 = hw.frames_for_tokens(t0), hw.frames_for_tokens(t0 + tn)
            text, imgs, _ = enc[k]
            want = hw.window_prompt("A snowy street at dusk.", hw.window_timeline(entries, f0 / 24, f1 / 24, nf[k], silent_since=0.0), True)
            ok &= text == want and text.startswith("A snowy street at dusk.") and text.endswith("One continuous shot, no cuts.")
            told.append([a for a in ("walks in", "sits down", "looks out") if a in text])
            ok &= told[-1] == [a for a, s, e in (("walks in", 0, 2), ("sits down", 2, 4.5), ("looks out", 4.5, 99))
                               if min(e, f1 / 24) - max(s, f0 / 24) > hw.MIN_LINE]
            if policy == "own_window":
                want_imgs = [v for v, fi in ((0.2, 0), (0.8, total - 1)) if f0 <= fi < f1]
            else:
                want_imgs = [0.2, 0.8]
            ok &= [round(float(im.mean()), 1) for im in imgs] == want_imgs
        check("long generation ({}): {} windows each get the scene + every silent action that runs through them; first/last images {}".format(
            policy, len(windows), "only in their own window" if policy == "own_window" else "in every window"), bool(ok))
        if policy == "own_window":
            print("    e.g. window 2 prompt:", repr(enc[1][0]))
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=False, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="carry_frames", carry_prefix_frames=22, overlap_frames=22, first_last_images="own_window", clip=GenClip(log)).result
    prompt = "Look: snowy dusk.\nTimeline:\n[0s-3s] walks\n[3s-7.3s] stops"
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), prompt, W, H, N, first_frame=first).result[:2]
    n0 = len(log)
    run(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))
    enc = log[n0:]
    windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 56, 22)
    ok = len(enc) == len(windows) and len(enc[0][1]) == 1 and all(len(e[1]) == 0 for e in enc[1:])
    f0 = hw.frames_for_tokens(windows[1][0]) / 24
    lines = hw.window_timeline(hw.split_timeline(prompt)[1], f0, f0 + 56 / 24, new_froms(windows)[1], silent_since=0.0)
    ok &= enc[1][0] == hw.window_prompt("Look: snowy dusk.", lines, False)
    check("long generation without a schedule: a Timeline in the prompt is re-timed per window; the first image only in window 1", ok)
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=False, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="carry_frames", carry_prefix_frames=22, overlap_frames=22, first_last_images="own_window", clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "plain prompt", W, H, N).result[:2]
    n0 = len(log)
    run(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))
    check("long generation, plain prompt, continuous_shot off: every window uses the prompt unchanged",
          len(log) > n0 and all(e[0] == "plain prompt" for e in log[n0:]))


def test_tile_count():
    ok = True
    for total in (24, 34, 48, 68, 84, 96, 120, 168, 240):
        for n in range(1, 7):
            for ov in (0, 8, 16):
                spans = hw.plan_tiles_count(total, n, ov)
                cover = spans[0][0] == 0 and spans[-1][1] == total and all(b[0] <= a[1] for a, b in zip(spans, spans[1:]))
                overl = all(a[1] - b[0] >= ov for a, b in zip(spans, spans[1:]))
                grid = all(s0 % 2 == 0 for s0, _ in spans) and len({b - a for a, b in spans}) == 1
                distinct = len({a for a, _ in spans}) == len(spans)
                ok &= cover and overl and grid and distinct and (len(spans) == n or (len(spans) < n and ov * 2 >= total))
    check("tile_count: N tiles across/down cover the frame with at least the chosen overlap", ok)


def test_tile_count_sampling(model):
    W, H, N = 640, 384, 56
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    m, c = patch(model, FakeClip(), frames=56, overlap=22, tiles=True, tov=96, tile_mode="tile_count", across=3, down=2)
    pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
    v, a = lat["samples"].unbind()
    sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 3)[1:]
    out, pieces = sample_pieces(m, pos, lat, sigmas)
    shapes = sorted({tuple(p["shapes"][0][-2:]) for p in pieces})
    ok = len(pieces) == 6 and out[0].shape == v.shape and bool(torch.isfinite(out[0]).all())
    check("tile_count 3 x 2 on a 640x384 frame samples 6 tiles of {} latents".format(shapes), ok)


def test_carry_frames(model):
    W, H, N = 384, 256, 175
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    m, c = patch(model, FakeClip(), frames=73, overlap=39, carry_frames=22)
    pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
    carries = []
    orig_pc = hw.piece_conds

    def spy(conds, k0, k1, ys_, xs_, *a, **kw):
        if a[3] is not None:
            carries.append((k0, a[3]))
        return orig_pc(conds, k0, k1, ys_, xs_, *a, **kw)
    hw.piece_conds = spy
    try:
        sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
        out, pieces = sample_pieces(m, pos, lat, sigmas)
    finally:
        hw.piece_conds = orig_pc
    windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 73, 39)
    ov_t, c_t = hw.tokens_for_frames(39), hw.tokens_for_frames(22)
    ok = len(windows) >= 2 and len(carries) == len(windows) - 1 and bool(torch.isfinite(out[0]).all())
    for j, (k0, carry) in enumerate(carries):
        p0 = windows[j][0]
        raw = pieces[j]["out"][0][:, :, k0 - p0 + ov_t - c_t:k0 - p0 + ov_t].float()
        ok &= carry["resolved_frame_index"] == hw.frames_for_tokens(ov_t - c_t) and carry["latent"].shape[2] == c_t
        ok &= torch.allclose(carry["latent"], raw, atol=1e-5) and carry.get("audio_latent") is not None
    check("carry_frames 22 of a 39-frame overlap: each window gets the last 22 overlap frames (at frame {}) as its guide".format(
        hw.frames_for_tokens(ov_t - c_t)), bool(ok))


def test_tile_sync(model):
    W, H, N = 640, 384, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    tw, th, tov = 384, 224, 96
    ys, xs = hw.plan_tiles(H // 16, th // 16, tov // 16), hw.plan_tiles(W // 16, tw // 16, tov // 16)
    tiles = [(y1 - y0, x1 - x0) for y0, y1 in ys for x0, x1 in xs]
    steps = 3
    outs = {}
    for sync in (False, True):
        m, c = patch(model, FakeClip(), frames=73, overlap=22, tiles=True, tw=tw, th=th, tov=tov,
                     tile_carry="sync" if sync else "own_tile")
        pos, lat = conditioning(c, plate, ref, W, H, N)
        calls = []
        orig_sf = comfy.samplers.sampling_function

        def spy(mdl, x, timestep, uncond, cond, *a, **kw):
            pl = cond[0]["model_conds"]["minimax_payload"].cond
            vref = next(r for r in pl["refs"] if r["kind"] in ("video", "video_audio"))
            calls.append((tuple(mdl.latent_shapes[0][-2:]), tuple(vref["latent"].shape[-2:]), x.shape[-1],
                          sum(math.prod(s_[1:]) for s_ in mdl.latent_shapes)))
            return orig_sf(mdl, x, timestep, uncond, cond, *a, **kw)
        comfy.samplers.sampling_function = spy
        try:
            sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", steps)
            out, pieces = sample_pieces(m, pos, lat, sigmas)
        finally:
            comfy.samplers.sampling_function = orig_sf
        windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 73, 22)
        outs[sync] = out
        if sync:
            ok = len(pieces) == len(windows) and all(tuple(p["shapes"][0][-2:]) == (H // 16, W // 16) for p in pieces)
            ok &= len(calls) == len(windows) * len(tiles) * steps
            ok &= all(c_[0] in tiles and c_[1] == c_[0] and c_[2] == c_[3] for c_ in calls)
            ok &= out[0].shape == lat["samples"].unbind()[0].shape and bool(torch.isfinite(out[0]).all())
            check("tile_carry sync: {} windows sampled over the whole frame, every step split into {} tile calls with the "
                  "tile's own (cropped) conditioning".format(len(windows), len(tiles)), bool(ok))
    check("tile_carry sync gives a different result from tiles one after another",
          not torch.allclose(outs[True][0], outs[False][0]) and bool(torch.isfinite(outs[True][1]).all()))


def test_multi_guide(model):
    W, H, N = 384, 256, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    pos, lat = conditioning(FakeClip(), plate, ref, W, H, N, guide=False)
    imgs = [torch.rand(1, H, W, 3), torch.rand(1, H, W, 3), torch.rand(22, H, W, 3)]
    idx = [0, -1, 40]
    chained = pos
    for im, i in zip(imgs, idx):
        chained = h3.MiniMaxH3AddGuide.execute(chained, lat, i, vae=FakeVAE(), image=im).result[0]
    # guide_1 left empty on purpose: slots are anchored in order, gaps skipped
    guides = {"guide_0": imgs[0], "guide_2": imgs[1], "guide_3": imgs[2]}
    frames = {"frame_idx_0": idx[0], "frame_idx_1": 77, "frame_idx_2": idx[1], "frame_idx_3": idx[2]}
    multi = pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), guides=guides, **frames).result[0]
    a, b = chained[0][1]["minimax_keyframes"], multi[0][1]["minimax_keyframes"]
    ok = len(a) == len(b) == 3
    ok &= all(x["resolved_frame_index"] == y["resolved_frame_index"] and torch.equal(x["latent"], y["latent"]) for x, y in zip(a, b))
    ok &= [k["resolved_frame_index"] for k in b] == [0, N - 1, 40] and b[2]["latent"].shape[2] == hw.tokens_for_frames(22)
    check("Multi Guide = chaining native Add Guide per image (frames 0, -1 -> {}, a 22-frame clip at 40)".format(N - 1), bool(ok))
    try:
        pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), guides={"guide_0": imgs[0], "guide_1": imgs[2]},
                                         frame_idx_0=0, frame_idx_1=N - 5)
        ok = False
    except ValueError as e:
        ok = "guide_1" in str(e)
    check("Multi Guide names the guide slot in errors (clip past the end)", ok)
    m, c = patch(model, FakeClip(), frames=56, overlap=22)
    pos2, lat2 = conditioning(c, plate, ref, W, H, N, guide=False)
    pos2 = pack.MiniMaxH3MultiGuide.execute(pos2, lat2, vae=FakeVAE(), guides=guides, **frames).result[0]
    sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
    out = run(m, pos2, lat2, sigmas)[0]["samples"].unbind()[0]
    check("Multi Guide guides run through the windowed sampler", bool(torch.isfinite(out).all()))
    # audio guides: one at an image's frame joins that image (like Add Guide with both), one alone stays audio-only
    aud = [{"waveform": torch.randn(1, 2, 44100 * 2), "sample_rate": 44100}, {"waveform": torch.randn(1, 2, 44100), "sample_rate": 44100}]
    av = FakeAudioVAE()
    chained = h3.MiniMaxH3AddGuide.execute(pos, lat, 40, vae=FakeVAE(), audio_vae=av, image=imgs[2], audio=aud[0]).result[0]
    chained = h3.MiniMaxH3AddGuide.execute(chained, lat, -30, audio_vae=av, audio=aud[1]).result[0]
    multi = pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), audio_vae=av, guides={"guide_0": imgs[2]},
                                             audios={"audio_0": aud[1], "audio_1": aud[0]}, frame_idx_0=40,
                                             audio_frame_idx_0=-30, audio_frame_idx_1=40).result[0]
    a, b = chained[0][1]["minimax_keyframes"], multi[0][1]["minimax_keyframes"]
    ok = len(a) == len(b) == 2 and "latent" not in b[1]
    for x, y in zip(a, b):
        ok &= x["resolved_frame_index"] == y["resolved_frame_index"] and set(x) == set(y)
        ok &= all(torch.equal(x[k], y[k]) for k in ("latent", "audio_latent") if k in x)
    check("Multi Guide audio: audio at an image's frame joins it, an audio alone is an audio-only guide (= native Add Guide)", bool(ok))


def test_prefix(model):
    W, H, N = 384, 256, 175
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    sigmas = None
    for label, kw in (("windows", {}), ("own_tile tiles", {"tiles": True, "tw": 256, "th": 160, "tov": 64, "tile_carry": "own_tile"}),
                      ("sync tiles", {"tiles": True, "tw": 256, "th": 160, "tov": 64, "tile_carry": "sync"})):
        m, c = patch2(model, FakeClip(), frames=73, carry_mode="prefix", carry_prefix=22, **kw)
        pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
        carries = []
        orig_pc = hw.piece_conds

        def spy(conds, k0, k1, ys_, xs_, *a, **kw2):
            carries.append(a[3])
            return orig_pc(conds, k0, k1, ys_, xs_, *a, **kw2)
        hw.piece_conds = spy
        try:
            sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
            out, pieces = sample_pieces(m, pos, lat, sigmas)
        finally:
            hw.piece_conds = orig_pc
        latent_t = lat["samples"].unbind()[0].shape[2]
        windows = hw.plan_windows(latent_t, 73, 22)
        ct = hw.tokens_for_frames(22)
        per_win = len(pieces) // len(windows)
        ok = len(windows) >= 3 and all(cc is None for cc in carries[-len(pieces):]) and bool(torch.isfinite(out[0]).all())
        for j, p in enumerate(pieces):
            wi = j // per_win
            mv, ma = p["mask"][:2] if p["mask"] is not None else (None, None)
            if wi == 0:
                ok &= mv is None or bool((mv == 1).all())
                continue
            ok &= mv is not None and bool((mv[:, :, :ct] == 0).all()) and bool((mv[:, :, ct:] == 1).all())
            ok &= bool((ma[..., :1] == 0).all()) and bool((ma[..., -1:] == 1).all())
            # the frozen frames come out exactly as they went in
            ok &= torch.allclose(p["out"][0][:, :, :ct].float(), p["lat"][0][:, :, :ct].float(), atol=1e-4)
        # and they are exactly the previous window's frames in the final output (no crossfade change)
        t1 = windows[1][0]
        if label == "windows":
            ok &= torch.allclose(out[0][:, :, t1:t1 + ct].float(), pieces[0]["out"][0][:, :, t1:t1 + ct].float(), atol=1e-4)
        check("prefix carry ({}): windows 2-{} start with the previous window's last 22 frames, frozen (mask 0, "
              "no guide, kept exactly), audio too".format(label, len(windows)), bool(ok))
    # carry_frames mode = the OLD node with the same settings
    a = run(*patch(model, FakeClip(), frames=73, overlap=39, carry_frames=22)[:1], *conditioning(patch(model, FakeClip(), frames=73, overlap=39, carry_frames=22)[1], plate, ref, W, H, N), sigmas)
    b = run(*patch2(model, FakeClip(), frames=73, carry_mode="carry_frames", carry_prefix=22, overlap=39)[:1], *conditioning(patch2(model, FakeClip(), frames=73, carry_mode="carry_frames", carry_prefix=22, overlap=39)[1], plate, ref, W, H, N), sigmas)
    check("new node in carry_frames mode = OLD node (overlap 39, carry 22), bit-identical",
          torch.equal(a[0]["samples"].unbind()[0], b[0]["samples"].unbind()[0]))
    try:
        patch2(model, FakeClip(), frames=56, carry_prefix=56)
        ok = False
    except ValueError as e:
        ok = "carry_prefix_frames" in str(e)
    check("prefix as long as the window is refused with a clear message", ok)


def test_long_generation_prefix(model):
    W, H, N = 384, 256, 175
    first, last = torch.full((1, H, W, 3), 0.2), torch.full((1, H, W, 3), 0.8)
    sched = "0s: walks in\n2s: sits down\n4.5s: looks out"
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule=sched, continuous_shot=True, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A snowy street at dusk.", W, H, N, first_frame=first,
                                                last_frame=last).result[:2]
    n0 = len(log)
    sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
    kf_seen = []
    orig_pc = hw.piece_conds

    def spy(conds, k0, k1, ys_, xs_, *a, **kw):
        r = orig_pc(conds, k0, k1, ys_, xs_, *a, **kw)
        kf_seen.append((k0, a[3], [k["resolved_frame_index"] for k in (r["positive"][0].get("minimax_keyframes") or [])]))
        return r
    hw.piece_conds = spy
    try:
        out, pieces = sample_pieces(m, pos, lat, sigmas)
    finally:
        hw.piece_conds = orig_pc
    lat_t = lat["samples"].unbind()[0].shape[2]
    windows = hw.plan_windows(lat_t, 56, 22)   # prefix 22 = the windows' overlap; overlap_frames (39) is not used
    ct = hw.tokens_for_frames(22)
    total = hw.frames_for_tokens(lat_t)
    entries = hw.parse_schedule(sched)
    enc = log[n0:]
    ok = len(windows) >= 3 and len(pieces) == len(windows) and len(enc) == len(windows) and bool(torch.isfinite(out[0]).all())
    for k, (t0, tn) in enumerate(windows):
        p = pieces[k]
        f0, f1 = hw.frames_for_tokens(t0), hw.frames_for_tokens(t0 + tn)
        ok &= enc[k][0] == hw.window_prompt("A snowy street at dusk.", hw.window_timeline(entries, f0 / 24, f1 / 24, new_froms(windows)[k], silent_since=0.0), True)
        carry, kfs = kf_seen[-len(windows) + k][1], kf_seen[-len(windows) + k][2]
        ok &= carry is None  # prefix: no guide clip
        # the first image is a guide only in window 1, the last image only in the last window
        want = ([0] if k == 0 else []) + ([total - 1 - f0] if k == len(windows) - 1 else [])
        ok &= sorted(kfs) == sorted(want)
        if k > 0:
            # frozen: everything already made (22 frames; more for a last window pulled back to full length)
            ck = max(a_ + b_ for a_, b_ in windows[:k]) - t0
            mv, ma = p["mask"][:2]
            ok &= ck >= ct and bool((mv[:, :, :ck] == 0).all()) and bool((mv[:, :, ck:] == 1).all()) and bool((ma[..., :1] == 0).all())
            ok &= torch.allclose(p["out"][0][:, :, :ck].float(), p["lat"][0][:, :, :ck].float(), atol=1e-4)
    check("long generation prefix: {} windows, each after the first starts with the previous window's last 22 "
          "frames frozen; timelines and first/last images as before".format(len(windows)), bool(ok))
    try:
        pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=True, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=56, overlap_frames=39, first_last_images="own_window")
        ok = False
    except ValueError as e:
        ok = "carry_prefix_frames" in str(e)
    check("long generation: a prefix as long as the window is refused with a clear message", ok)
    m2 = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=True, window_frames=124, short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=39, overlap_frames=39, first_last_images="own_window").result[0]
    w = [w_ for w_ in m2.wrappers[comfy.patcher_extension.WrappersMP.OUTER_SAMPLE].values()][0][0]
    schema = pack.MiniMaxH3LongGeneration.define_schema()
    names = [i.id for i in schema.inputs]
    dflt = {i.id: getattr(i, "default", None) for i in schema.inputs}
    ok = w.carry_mode == "prefix" and w.overlap_frames == 39 and w.carry_overlap
    ok &= names == ["model", "clip", "prompt_schedule", "continuous_shot", "window_frames", "short_final_window",
                    "min_final_window_frames", "carry_mode", "carry_prefix_frames", "overlap_frames", "first_last_images",
                    "skip_tail", "keystone", "keystone_step", "audio_fade_frames", "hard_cuts", "auto_windows",
                    "memory_frames", "voice_memory", "vae", "look_lock",
                    "keystone_strength"]
    ok &= dflt["skip_tail"] is False and dflt["keystone"] is False and dflt["audio_fade_frames"] == 0
    ok &= dflt["hard_cuts"] is False and dflt["auto_windows"] is False
    ok &= dflt["memory_frames"] == 0 and dflt["voice_memory"] is False and dflt["look_lock"] is False and dflt["keystone_strength"] == "normal"
    ok &= dflt["carry_mode"] == "prefix" and dflt["carry_prefix_frames"] == 39
    check("long generation: settings in the new order, no carry_overlap switch (always on), prefix 39 by default", bool(ok))


def test_until(model):
    hg = importlib.import_module(pack.__name__ + ".h3_guides")
    a, b = torch.zeros(1, 2, 1, 2, 2), torch.zeros(1, 2, 3)
    kfs = [{"resolved_frame_index": 0, "latent": a, "audio_latent": b, hg.UNTIL: {"latent": 2, "audio_latent": 0}},
           {"resolved_frame_index": 5, "latent": a, hg.UNTIL: {"latent": 1, "audio_latent": 0}},
           {"resolved_frame_index": 9, "latent": a}]
    k1, ch1 = hg.release(kfs, 1)
    k2, ch2 = hg.release(kfs, 2)
    ok = len(hg.release(kfs, 0)[0]) == 3 and not hg.release(kfs, 0)[1]
    ok &= ch1 and [k["resolved_frame_index"] for k in k1] == [0, 9] and k1[0]["latent"] is not None
    ok &= ch2 and k2[0]["latent"] is None and k2[0]["audio_latent"] is not None and len(k2) == 2
    check("until_step release: each part (video / audio) of a guide is left out from its step on", bool(ok))

    W, H, N = 384, 256, 124
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    imgs = [torch.rand(1, H, W, 3), torch.rand(1, H, W, 3)]
    aud = {"waveform": torch.randn(1, 2, 44100), "sample_rate": 44100}

    def build(order, frames=0):
        clip = FakeClip()
        mdl = model
        if order == "v2v_first":
            mdl, clip = patch2(mdl, clip, frames=frames, carry_prefix=22)
        elif order == "mg_first":
            clip = patch2(model, clip, frames=frames, carry_prefix=22)[1]  # the CLIP routed through the V2V node
        pos, lat = conditioning(clip, plate, ref, W, H, N, guide=False)
        pos, mdl = pack.MiniMaxH3MultiGuide.execute(
            pos, lat, model=mdl, vae=FakeVAE(), audio_vae=FakeAudioVAE(), guides={"guide_0": imgs[0], "guide_1": imgs[1]},
            audios={"audio_0": aud}, frame_idx_0=0, frame_idx_1=40, until_step_0=1, until_step_1=-1,
            audio_frame_idx_0=0, audio_until_step_0=2).result
        if order == "mg_first":
            mdl = patch2(mdl, clip, frames=frames, carry_prefix=22)[0]
        return mdl, pos, lat

    seen = []

    def spy(executor, *args, **kwargs):
        pl = kwargs.get("minimax_payload") or {}
        seen.append([(k["resolved_frame_index"], k.get("latent") is not None, k.get("audio_latent") is not None)
                     for k in pl.get("keyframes") or []])
        return executor(*args, **kwargs)

    outs = {}
    for order, frames in (("alone", 0), ("mg_first", 56), ("v2v_first", 56)):
        mdl, pos, lat = build(order, frames)
        mdl = mdl.clone()
        mdl.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "test_spy", spy)
        seen.clear()
        sigmas = comfy.samplers.calculate_sigmas(mdl.get_model_object("model_sampling"), "simple", 3)
        outs[order] = run(mdl, pos, lat, sigmas)[0]["samples"].unbind()[0]
        outs[order + "_seen"] = list(seen)
    s0 = outs["alone_seen"]
    ok = len(s0) == 3 and s0[0] == [(0, True, True), (40, True, False)]
    ok &= s0[1] == [(0, False, True), (40, True, False)] and s0[2] == [(40, True, False)]
    check("until_step (Multi Guide alone, 3 steps): guide_0 for step 1, its audio for steps 1-2, guide_1 the whole run", bool(ok))
    sw = outs["mg_first_seen"]
    ok = len(sw) >= 6 and sw[0][:1] == [(0, True, True)] and sw[1][:1] == [(0, False, True)]
    check("until_step with windows: guide_0 (frame 0, window 1) is released after its step", bool(ok))
    check("until_step works the same with Multi Guide before or after the V2V node (same result, same released guides)",
          torch.equal(outs["mg_first"], outs["v2v_first"]) and outs["mg_first_seen"] == outs["v2v_first_seen"]
          and bool(torch.isfinite(outs["mg_first"]).all()))
    pos, lat = conditioning(FakeClip(), plate, ref, W, H, N, guide=False)
    try:
        pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), guides={"guide_0": imgs[0]}, frame_idx_0=0, until_step_0=2)
        ok = False
    except ValueError as e:
        ok = "guide_0" in str(e) and "model" in str(e)
    p_all, m_out = pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), guides={"guide_0": imgs[0]}, frame_idx_0=0).result
    check("until_step without the model connected is refused; with the default -1 the node works without a model",
          ok and m_out is None and len(p_all[0][1]["minimax_keyframes"]) == 1 and hg.UNTIL not in p_all[0][1]["minimax_keyframes"][0])
    # 0 = switched off: that guide is left out (no model needed); the others stay
    p0 = pack.MiniMaxH3MultiGuide.execute(pos, lat, vae=FakeVAE(), audio_vae=FakeAudioVAE(),
                                          guides={"guide_0": imgs[0], "guide_1": imgs[1]}, audios={"audio_0": aud},
                                          frame_idx_0=0, frame_idx_1=40, until_step_0=0, audio_frame_idx_0=0).result[0]
    k0 = p0[0][1]["minimax_keyframes"]
    check("until_step 0 switches a guide off: guide_0 left out, its audio at the same frame kept as an audio-only guide",
          [(k["resolved_frame_index"], k.get("latent") is not None, k.get("audio_latent") is not None) for k in k0]
          == [(40, True, False), (0, False, True)])


def test_extend(model):
    W, H, N = 384, 256, 175
    clip_frames = torch.rand(100, H, W, 3)
    audio = {"waveform": torch.rand(1, 2, 32000 * 5), "sample_rate": 32000}
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip_frames, audio, FakeAudioVAE()).result
    v, a = lat2["samples"].unbind()
    mv, ma = lat2["noise_mask"].unbind()
    tk, ticks = hw.tokens_for_frames(90), hw.audio_ticks(90)
    want_v = FakeVAE().encode(clip_frames[10:])   # extended after: the clip keeps its end (the seam), drops 10 at the start
    want_a = FakeAudioVAE().encode(audio["waveform"][:1].movedim(1, -1))[..., hw.audio_ticks(10):]
    ok = n == 90 and s0 == 0 and torch.equal(v[:, :, :tk], want_v[:, :, :tk]) and torch.equal(a[..., :ticks], want_a[..., :ticks])
    ok &= float(mv[:, :, :tk].max()) == 0 and float(mv[:, :, tk:].min()) == 1
    ok &= float(ma[..., :ticks].max()) == 0 and float(ma[..., ticks:].min()) == 1
    ok &= hw.frozen_frames(mv) == 90
    check("Extend Video: a 100-frame clip freezes 90 frames (17k+5) and their audio; mask 0 there, 1 after", bool(ok))
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 3)
    for name, out in (("SamplerCustomAdvanced", run(model, pos, lat2, sigmas)[0]["samples"].unbind()),
                      ("KSampler", nodes.common_ksampler(model, 1, 3, 1.0, "euler", "simple", pos, pos, lat2)[0]["samples"].unbind())):
        ok = torch.allclose(out[0][:, :, :tk].float(), v[:, :, :tk].float(), atol=1e-4)
        ok &= torch.allclose(out[1][..., :ticks].float(), a[..., :ticks].float(), atol=1e-4)
        ok &= not torch.allclose(out[0][:, :, tk:].float(), v[:, :, tk:].float()) and bool(torch.isfinite(out[0]).all())
        check("Extend Video through a plain {} (no windows): the frozen frames and audio come out unchanged, the rest "
              "is generated".format(name), bool(ok))
    try:
        pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), torch.rand(180, H, W, 3)); ok = False
    except ValueError:
        ok = True
    try:
        pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip_frames, audio); ok = False
    except ValueError:
        ok &= True
    small = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), torch.rand(30, 128, 192, 3)).result
    ok &= small[1] == 22 and small[2] == 0 and float(small[0]["noise_mask"].unbind()[1].min()) == 1  # resized; no audio -> audio generated
    check("Extend Video: a clip that fills the latent, or audio without audio_vae, is refused; a smaller clip is resized", ok)
    # with Long Generation: window 1 starts from the clip, actions before its end are left out, frozen frames kept
    log = []
    sched = "0s: walks in\n2s: sits down\n4.5s: looks out\n6s: waves"
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule=sched, continuous_shot=True, window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A snowy street at dusk.", W, H, N).result[:2]
    lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip_frames, audio, FakeAudioVAE()).result
    n0 = len(log)
    out = run(m, pos, lat2, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))[0]["samples"].unbind()
    v, a = lat2["samples"].unbind()
    texts = [e[0] for e in log[n0:]]
    ok = torch.allclose(out[0][:, :, :tk].float(), v[:, :, :tk].float(), atol=1e-4)
    ok &= torch.allclose(out[1][..., :ticks].float(), a[..., :ticks].float(), atol=1e-4)
    ok &= not any("walks in" in t or "sits down" in t for t in texts)   # 0 s and 2 s: inside the 3.75 s clip
    spans = [(hw.frames_for_tokens(t) / 24, hw.frames_for_tokens(t + n) / 24) for t, n in hw.plan_windows(v.shape[2], 56, 22)
             if t + n > tk]                                              # windows inside the clip are skipped, with their prompts
    for x, b, e in (("looks out", 4.5, 6), ("waves", 6, 99)):       # silent: told to every window they run through
        ok &= [x in t for t in texts] == [min(e, w1) - max(b, w0) > hw.MIN_LINE for w0, w1 in spans]
    check("Extend Video + Long Generation: the clip is kept through the windows, timeline actions inside the clip "
          "are left out, later ones told to the windows they run through", bool(ok))
    print("    window prompts:", [t.split("Timeline:")[-1].strip()[:60] for t in texts])


def test_extend_position(model):
    """position: the clip at the start, the end (extend before) or a custom frame on the 17-frame grid."""
    W, H, N = 384, 256, 175                       # 175 frames = 52 latent frames
    clip_frames = torch.rand(56, H, W, 3)         # 56 = 17*3+5: 17 latent frames
    audio = {"waveform": torch.rand(1, 2, 32000 * 3), "sample_rate": 32000}
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 3)
    want_v = FakeVAE().encode(clip_frames)
    want_a = FakeAudioVAE().encode(audio["waveform"][:1].movedim(1, -1))
    S, E, C = pack.POSITIONS
    seen = []
    for position, frame_idx, start in ((E, 0, 119), (C, 34, 34), (C, 40, 34), (C, 17, 17), (C, 119, 119), (S, 51, 0)):
        lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip_frames, audio, FakeAudioVAE(), position, frame_idx).result
        v, a = lat2["samples"].unbind()
        mv, ma = lat2["noise_mask"].unbind()
        t0, tk = start // 17 * 5, hw.tokens_for_frames(56)
        a0, a1 = hw.audio_ticks(start), hw.audio_ticks(start + 56)
        ok = n == 56 and s0 == start and hw.frames_for_tokens(t0) == start and t0 + tk <= v.shape[2]
        ok &= torch.equal(v[:, :, t0:t0 + tk], want_v[:, :, :tk]) and torch.equal(a[..., a0:a1], want_a[..., :a1 - a0])
        ok &= float(mv[:, :, t0:t0 + tk].max()) == 0 and float(ma[..., a0:a1].max()) == 0
        ok &= float(mv.sum()) == mv[0, 0].numel() - tk * mv.shape[-1] * mv.shape[-2]          # mask 1 everywhere else
        ok &= float(ma.sum()) == ma[0, 0].numel() - (a1 - a0) * ma.shape[-2]
        if (position, frame_idx) in ((E, 0), (C, 34)):
            out = run(model, pos, lat2, sigmas)[0]["samples"].unbind()
            ok &= torch.allclose(out[0][:, :, t0:t0 + tk].float(), v[:, :, t0:t0 + tk].float(), atol=1e-4)
            ok &= torch.allclose(out[1][..., a0:a1].float(), a[..., a0:a1].float(), atol=1e-4)
            rest = torch.cat([out[0][:, :, :t0], out[0][:, :, t0 + tk:]], 2).float()
            rest_in = torch.cat([v[:, :, :t0], v[:, :, t0 + tk:]], 2).float()
            ok &= not torch.allclose(rest, rest_in) and bool(torch.isfinite(out[0]).all())
        seen.append((position.split()[0], frame_idx, s0, ok))
    check("Extend Video position: end puts the clip at the end (extend before), custom starts it at frame_idx (40 "
          "rounds to 34), start ignores frame_idx; video and audio frozen there, the rest generated around it: {}".format(
              [(p, f, s) for p, f, s, _ in seen]), all(o for *_, o in seen))
    try:
        pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip_frames, None, None, C, 136); ok = False
    except ValueError as e:
        ok = "119" in str(e)
    check("Extend Video position custom: a start that runs past the end is refused, naming the latest start that fits", ok)
    # a 50-frame clip uses 39 frames (17*2+5), keeping the seam side: its last 39 at the start (extend after),
    # its first 39 at the end (extend before)
    clip50 = torch.rand(50, H, W, 3)
    aud50 = {"waveform": torch.rand(1, 2, 32000 * 50 // 24), "sample_rate": 32000}
    za50 = FakeAudioVAE().encode(aud50["waveform"][:1].movedim(1, -1))
    ok = True
    for position, frames, skip, start in ((E, clip50[:39], 0, 136), (S, clip50[11:], 11, 0)):
        lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), clip50, aud50, FakeAudioVAE(), position, 0).result
        v, a = lat2["samples"].unbind()
        t0, a0, a1 = s0 // 17 * 5, hw.audio_ticks(s0), hw.audio_ticks(s0 + 39)
        o = hw.audio_ticks(skip)
        ok &= n == 39 and s0 == start and torch.equal(v[:, :, t0:t0 + 12], FakeVAE().encode(frames)[:, :, :12])
        ok &= torch.equal(a[..., a0:a1], za50[..., o:o + a1 - a0])
    check("Extend Video: a 50-frame clip keeps the seam side: its last 39 frames (and their audio) at the start, "
          "its first 39 at the end", ok)
    one = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), torch.rand(3, H, W, 3), None, None, E, 0).result
    ok = one[1] == 1 and one[2] % 17 == 0 and one[2] + 1 <= N
    check("Extend Video position end: a clip shorter than 5 frames (1 latent frame) lands on the last block start", ok)


def longgen(model, **kw):
    args = dict(prompt_schedule="", continuous_shot=True, window_frames=56, short_final_window=False,
                min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22, overlap_frames=39,
                first_last_images="own_window")
    args.update(kw)
    return pack.MiniMaxH3LongGeneration.execute(model, **args).result[0]


def test_skip_tail(model):
    T = hw.tokens_for_frames(736)
    plain, skipped = hw.plan_windows(T, 124, 39), hw.plan_windows(T, 124, 39, 0, 5)
    ok = all(b[0] - a[0] == 37 - 12 for a, b in zip(plain, plain[1:-1]))
    ok &= all(b[0] - a[0] == 37 - 12 - 5 for a, b in zip(skipped, skipped[1:-1]))
    ok &= all(s0 % 5 == 0 for s0, _ in skipped) and skipped[-1][0] + skipped[-1][1] == T and len(skipped) > len(plain)
    ok &= hw.plan_windows(hw.tokens_for_frames(56), 22, 5, 0, 5) == hw.plan_windows(hw.tokens_for_frames(56), 22, 5)
    check("skip_tail planning: each next window starts 17 frames (5 latents) earlier; too-short windows skip nothing", ok)
    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    for mode in ("prefix", "carry_frames"):
        m = longgen(model, skip_tail=True, carry_mode=mode, carry_prefix_frames=22, overlap_frames=22)
        out, pieces = sample_pieces(m, pos, lat, sigmas)
        lat_t = lat["samples"].unbind()[0].shape[2]
        windows = hw.plan_windows(lat_t, 56, 22, 0, 5)
        ok = len(pieces) == len(windows) >= 3 and bool(torch.isfinite(out[0]).all())
        for k in range(1, len(windows)):
            t0 = windows[k][0]
            good = max(a_ + b_ for a_, b_ in windows[:k]) - 5     # the previous window's tail is skipped
            ck = good - t0
            if mode == "prefix":
                mv = pieces[k]["mask"][0]
                ok &= ck == hw.tokens_for_frames(22) and bool((mv[:, :, :ck] == 0).all()) and bool((mv[:, :, ck:] == 1).all())
            if k < len(windows) - 1 or windows[k][0] >= good:
                # the skipped tail is not kept: the final video there is this window's frames
                tail = slice(good, good + 5)
                nxt = pieces[k]["out"][0][:, :, good - t0:good - t0 + 5]
                ok &= torch.allclose(out[0][:, :, tail].float(), nxt.float() / 1.0, atol=1e-3) or mode == "carry_frames"
        check("skip_tail ({}): windows carry the frames before the previous window's last 17, which the next window "
              "makes again".format(mode), bool(ok))


def test_keystone(model):
    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 3)
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    m = longgen(model, keystone=True, keystone_step=1)
    holder = [w_ for w_ in m.wrappers[comfy.patcher_extension.WrappersMP.OUTER_SAMPLE].values()][0][0]
    seen = []

    class Spy:
        def __init__(self, tag):
            self.tag = tag

        def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            st = holder.key_state
            sh = kwargs.get("latent_shapes")
            if st is not None and sh is not None:
                v = comfy.utils.unpack_latents(x, sh)[0]
                seen.append((self.tag, id(st), hg.current_step(t, transformer_options), v[:, :, 0:1].detach().float().cpu().clone(),
                             st["key"].float().cpu(), st["real"].float().cpu()))
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
    # outer spy (before the keystone swap) and inner spy (after it)
    m2 = m.clone()
    ks = m2.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL][hw.KEYSTONE_KEY]
    m2.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, hw.KEYSTONE_KEY)
    m2.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "spy_outer", Spy("outer"))
    for w_ in ks:
        m2.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, hw.KEYSTONE_KEY, w_)
    m2.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "spy_inner", Spy("inner"))
    out, pieces = sample_pieces(m2, pos, lat, sigmas)
    import comfy.ldm.minimax.model as mm
    aug = getattr(mm, "VISUAL_COND_TIMESTEP", 1.0)
    outer = {(sid, n): v for n, (tag, sid, step, v, k_, r_) in enumerate([e for e in seen if e[0] == "outer"])}
    inner = [e for e in seen if e[0] == "inner"]
    outer_l = [e for e in seen if e[0] == "outer"]
    ok = len(inner) == len(outer_l) > 0
    swapped = kept = 0
    for (_, _, step, vi, key, real), (_, _, step_o, vo, _, _) in zip(inner, outer_l):
        diff = vi - vo
        if step >= 1:
            ok &= torch.allclose(diff, aug * (key - real).expand_as(diff), atol=1e-3)
            swapped += 1
        else:
            ok &= torch.allclose(diff, torch.zeros_like(diff), atol=1e-6)
            kept += 1
    # the keystone is window 1's first latent frame, and every result frame is unchanged where frozen
    lat_t = lat["samples"].unbind()[0].shape[2]
    windows = hw.plan_windows(lat_t, 56, 22)
    ok &= swapped > 0 and kept > 0 and len(pieces) == len(windows)
    for k in range(1, len(windows)):
        ck = max(a_ + b_ for a_, b_ in windows[:k]) - windows[k][0]
        ok &= torch.allclose(pieces[k]["out"][0][:, :, :ck].float(), pieces[k]["lat"][0][:, :, :ck].float(), atol=1e-4)
    check("keystone: from keystone_step on the model sees window 1's first frame in place of each later window's first "
          "frame ({} swapped, {} kept calls); the window's real frames stay in the result".format(swapped, kept), bool(ok))
    m3 = longgen(model, keystone=True, carry_mode="carry_frames", overlap_frames=22)
    out3 = run(m3, pos, lat, sigmas)[0]["samples"].unbind()
    check("keystone with carry_frames: not used (prefix only), runs normally", bool(torch.isfinite(out3[0]).all()))


def test_keystone_strong(model):
    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 3)
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 56, 22)
    import comfy.ldm.minimax.model as mm
    aug = getattr(mm, "VISUAL_COND_TIMESTEP", 1.0)

    def shown(**kw):
        """The result, the window pieces, and what each model call was shown minus what the sampler held."""
        m = longgen(model, keystone=True, keystone_step=1, **kw)
        holder = [w_ for w_ in m.wrappers[comfy.patcher_extension.WrappersMP.OUTER_SAMPLE].values()][0][0]
        calls, held = [], []

        def video(x, kwargs):
            return comfy.utils.unpack_latents(x, kwargs["latent_shapes"])[0].detach().float().cpu().clone()

        def outer(executor, x, t, *a, **k):
            held.append(video(x, k))
            return executor(x, t, *a, **k)

        def inner(executor, x, t, *a, **k):
            if holder.key_state is not None:
                opts = a[3] if len(a) > 3 else k.get("transformer_options", {})
                calls.append((id(holder.key_state), hg.current_step(t, opts), video(x, k) - held[-1]))
            return executor(x, t, *a, **k)
        AM = comfy.patcher_extension.WrappersMP.APPLY_MODEL
        ks = m.wrappers[AM][hw.KEYSTONE_KEY]
        m.remove_wrappers_with_key(AM, hw.KEYSTONE_KEY)
        m.add_wrapper_with_key(AM, "spy_outer", outer)
        for w_ in ks:
            m.add_wrapper_with_key(AM, hw.KEYSTONE_KEY, w_)
        m.add_wrapper_with_key(AM, "spy_inner", inner)
        out, pieces = sample_pieces(m, pos, lat, sigmas)
        return out, pieces, calls

    out, pieces, calls = shown(keystone_strength="strong")
    n = hw.tokens_for_frames(22) - 2
    per = len(calls) // (len(windows) - 1)
    ok = len(calls) == per * (len(windows) - 1) and per >= 3
    for k in range(1, len(windows)):
        t0 = windows[k][0]
        held = max(a + b for a, b in windows[:k]) - t0
        n = max(1, held - 2)
        real, key = pieces[k]["lat"][0].float(), out[0].float()
        for _, step, diff in calls[(k - 1) * per:k * per]:
            want = torch.zeros_like(diff)
            if step >= 1:
                want[:, :, :n] = aug * (key[:, :, :n] - real[:, :, :n])
            ok &= torch.allclose(diff, want, atol=1e-3)
        ok &= torch.allclose(pieces[k]["out"][0][:, :, :held].float(), real[:, :, :held], atol=1e-4)
    check("keystone_strength strong: the model sees window 1's opening in place of all carried frames but the last 8; the "
          "window's real frames stay in the result", bool(ok))
    a, b = shown()[0], shown(keystone_strength="normal")[0]
    check("keystone_strength: normal is the default and strong gives another result",
          torch.equal(a[0], b[0]) and not torch.allclose(a[0], out[0], atol=1e-4))
    a, b = (shown(keystone_strength=s, carry_prefix_frames=5)[0] for s in ("normal", "strong"))
    short = hw.plan_windows(a[0].shape[2], 56, 5)
    end = sum(short[-2])                 # the last window is pulled back to full length, so it carries more
    check("keystone_strength strong: with 5 carried frames the last ones stay real, so it is the normal keystone",
          max(x + y for x, y in short[:-1]) - short[-1][0] > 2 and torch.allclose(a[0][:, :, :end], b[0][:, :, :end], atol=1e-5))


def test_audio_fade(model):
    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    m = longgen(model, audio_fade_frames=7)
    out, pieces = sample_pieces(m, pos, lat, sigmas)
    R = hw.audio_ticks(7)
    ok = len(pieces) >= 3 and bool(torch.isfinite(out[1]).all())
    for p_ in pieces[1:]:
        ma = p_["mask"][1].flatten(0, -2)[0] if p_["mask"][1].ndim > 1 else p_["mask"][1]
        ma = p_["mask"][1].reshape(-1, p_["mask"][1].shape[-1])[0]
        held = int((ma < 1).sum())
        ramp = ma[held - R:held]
        ok &= held > R and bool((ma[:held - R] == 0).all()) and bool((ramp > 0).all()) and bool((ramp < 1).all())
        ok &= bool((ramp[1:] > ramp[:-1]).all()) and bool((ma[held:] == 1).all())
    check("audio_fade_frames 7: the last {} held audio ticks ramp from frozen toward generated; the rest of the held "
          "audio stays frozen".format(R), bool(ok))


def test_extend_latent(model):
    W, H, N = 384, 256, 175
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    v_t, a_t = hw.tokens_for_frames(73), hw.audio_ticks(73)
    cv = torch.randn(1, lat["samples"].unbind()[0].shape[1], v_t, H // 16, W // 16)
    ca = torch.randn((1,) + tuple(lat["samples"].unbind()[1].shape[1:-1]) + (a_t,))
    clip_lat = {"samples": comfy.nested_tensor.NestedTensor((cv, ca))}
    S, E, C = pack.POSITIONS
    ok = True
    for position, start in ((S, 0), (E, 175 - 73)):
        lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), None, None, None, position, 0, clip_lat).result
        v, a = lat2["samples"].unbind()
        mv, ma = lat2["noise_mask"].unbind()
        t0, tk = s0 // 17 * 5, v_t
        a0, a1 = hw.audio_ticks(s0), hw.audio_ticks(s0 + 73)
        ok &= n == 73 and s0 == start and torch.equal(v[:, :, t0:t0 + tk], cv) and torch.equal(a[..., a0:a1], ca[..., :a1 - a0])
        ok &= float(mv[:, :, t0:t0 + tk].max()) == 0 and float(ma[..., a0:a1].max()) == 0
    check("Extend Video clip_latent: the clip's latent (video and audio) is frozen as it is, at the start and at the end", ok)
    # a longer latent keeps the seam side in whole 17-frame blocks
    cv2 = torch.randn(1, cv.shape[1], hw.tokens_for_frames(73) + 3, H // 16, W // 16)
    lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), None, None, None, S, 0, {"samples": cv2}).result
    ok = n == 85 and torch.equal(lat2["samples"].unbind()[0][:, :, :v_t + 3], cv2)   # 25 latents = 85 frames (17k)
    bad = 0
    for args in (dict(clip=None), dict(clip={"samples": torch.randn(1, cv.shape[1], v_t, H // 16 + 2, W // 16)})):
        try:
            pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), None, None, None, S, 0, args["clip"])
        except ValueError:
            bad += 1
    ok &= bad == 2
    out = run(model, pos, pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), None, None, None, E, 0, clip_lat).result[0],
              comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2))[0]["samples"].unbind()
    ok &= torch.allclose(out[0][:, :, -v_t:].float(), cv.float(), atol=1e-4)
    check("Extend Video clip_latent: a longer latent is cut in whole blocks; nothing connected or a different size is "
          "refused; the frozen latent comes out of the sampler unchanged", bool(ok))


def test_hard_cuts(model):
    # the issue's case: 362 frames, window 158, prefix 39, skip_tail; cuts at 7 s and 11 s
    sched = hw.parse_schedule("0s: [Shot 1] Full-body shot of <Picture 1> alone, waving to the right.\n"
                              "7s: [Shot 2] Hard cut to <Picture 2> alone, smiling and waving back.\n"
                              "11s: [Shot 3] Hard cut to a wide shot of <Picture 1> and <Picture 2> exchanging a high five.")
    T = hw.tokens_for_frames(362)
    shots = hw.plan_shots(sched, T)
    windows, cut_at = hw.plan_shot_windows(T, shots, 158, 39, 0, 5)
    cuts = [hw.frames_for_tokens(t) for t, _ in shots]
    ok = cuts == [170, 272] and [i for _, i in shots] == [1, 2] and sorted(hw.frames_for_tokens(t) for t in cut_at) == cuts
    ok &= all(t0 % 5 == 0 for t0, _ in windows) and windows[-1][0] + windows[-1][1] == T
    for k, (t, _) in enumerate(shots):
        before = [w for w in windows if w[0] < t]
        ok &= max(a + b for a, b in before) >= t + 2     # the shot before reaches the cut
        ok &= (t, ) == tuple(w[0] for w in windows if w[0] == t)
    ok &= hw.shot_text("[Shot 2] Hard cut to <Picture 2> alone, smiling") == "<Picture 2> alone, smiling"
    ok &= hw.shot_text("cut: a wide shot") == "A wide shot" and hw.shot_text("he waves") == "he waves"
    ok &= hw.is_cut("[Shot 3] x") and hw.is_cut("Cut: x") and hw.is_cut("hard cut to x") and not hw.is_cut("he cuts bread")
    check("hard_cuts planning (issue #2's case): cuts at 7 s / 11 s snap to frames 170 / 272, a window starts at each, "
          "the shot before reaches the cut: {}".format([(hw.frames_for_tokens(a), hw.frames_for_tokens(a + b) - 1) for a, b in windows]), ok)

    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
    sched_txt = ("0s: [Shot 1] the man walks in\n2s: he stops\n3s: [Shot 2] Hard cut to the woman waving\n"
                 "5s: cut: a wide shot of both")
    for source in ("schedule", "prompt"):
        log = []
        if source == "schedule":
            m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule=sched_txt, continuous_shot=True,
                window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix",
                carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", hard_cuts=True,
                clip=GenClip(log)).result
            prompt = "A street at dusk."
        else:
            m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=True,
                window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix",
                carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", hard_cuts=True,
                clip=GenClip(log)).result
            prompt = ("A street at dusk.\n[0s-2s] [Shot 1] the man walks in\n[2s-3s] he stops\n"
                      "[3s-5s] [Shot 2] Hard cut to the woman waving\n[5s-7.3s] cut: a wide shot of both")
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), prompt, W, H, N).result[:2]
        n0 = len(log)
        out, pieces = sample_pieces(m, pos, lat, sigmas)
        T = lat["samples"].unbind()[0].shape[2]
        ents = hw.parse_schedule(sched_txt) if source == "schedule" else hw.split_timeline(prompt)[1]
        shots = hw.plan_shots(ents, T)
        windows, cut_at = hw.plan_shot_windows(T, shots, 56, 22, 0, 0)
        texts = [e[0] for e in log[n0:]]
        ok = [hw.frames_for_tokens(t) for t, _ in shots] == [68, 119] and len(pieces) == len(windows) == len(texts)
        out_v = out[0]
        for k, (t0, tn) in enumerate(windows):
            mv = pieces[k]["mask"][0] if pieces[k]["mask"] is not None else None
            txt = texts[k]
            f0 = hw.frames_for_tokens(t0)
            shot = 0 if f0 < 68 else (1 if f0 < 119 else 2)
            if t0 in cut_at:
                ok &= mv is None or bool((mv == 1).all())                       # nothing frozen at a cut
                nxt = windows[k + 1][0] if k + 1 < len(windows) else T
                keep = min(nxt, t0 + tn) - t0
                ok &= torch.allclose(out_v[:, :, t0:t0 + keep].float(), pieces[k]["out"][0][:, :, :keep].float(), atol=1e-4)
            elif k > 0:
                ok &= mv is not None and bool((mv[:, :, :hw.tokens_for_frames(22)] == 0).all())  # carried within a shot
            told = {"man": "walks in" in txt or "stops" in txt, "woman": "woman waving" in txt, "wide": "wide shot" in txt}
            said = [k_ for k_, v in told.items() if v]
            ok &= said in ([], [["man"], ["woman"], ["wide"]][shot]) and (said != [] or t0 not in cut_at)
            ok &= "Hard cut" not in txt and "[Shot" not in txt and "cut:" not in txt
            if t0 in cut_at:
                ok &= "[0s-" in txt     # the shot's first line starts at the window's start
        check("hard_cuts ({}): a new window starts at each cut with nothing frozen or crossfaded, windows within a shot "
              "carry as usual, each window is told only its own shot's lines (cut markers removed)".format(source), bool(ok))
        print("    prompts:", [t.split("Timeline:")[-1].strip().replace("\n", " | ")[:70] for t in texts])
    # hard_cuts on but no cut lines: same as before
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="0s: he walks\n3s: he waves", continuous_shot=True,
        window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix",
        carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", hard_cuts=True, clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "x", W, H, N).result[:2]
    o1 = run(m, pos, lat, sigmas)[0]["samples"].unbind()[0]
    m2, c2 = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="0s: he walks\n3s: he waves", continuous_shot=True,
        window_frames=56, short_final_window=False, min_final_window_frames=22, carry_mode="prefix",
        carry_prefix_frames=22, overlap_frames=39, first_last_images="own_window", hard_cuts=False, clip=GenClip([])).result
    pos2, lat2 = h3.MiniMaxH3ImageToVideo.execute(c2, FakeVAE(), "x", W, H, N).result[:2]
    o2 = run(m2, pos2, lat2, sigmas)[0]["samples"].unbind()[0]
    check("hard_cuts with no cut lines gives the same result as hard_cuts off", torch.allclose(o1, o2))


def test_hard_cuts_refs(model):
    """hard_cuts: each shot gets only the pictures its lines name, plus those named only in the scene."""
    W, H, N = 384, 256, 175
    imgs = [torch.full((1, 128, 192, 3), v) for v in (0.1, 0.4, 0.7, 0.9)]   # father, mother, son, room
    prompt = ("<Picture 1> is the father. <Picture 2> is the mother. <Picture 3> is the son. <Picture 4> is the room, "
              "the same in every shot.\n\nThe room from <Picture 4> at night. Every shot is a close-up of one person.\n"
              "[0s-2.8s] [Shot 1] Close-up of the father from <Picture 1>. He sighs.\n"
              "[2.8s-5s] [Shot 2] Hard cut to a close-up of the mother from <Picture 2>. She answers.\n"
              "[5s-7.3s] [Shot 3] Hard cut to a wide shot of <Picture 3> and <Picture 1> at the table.")
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=True, window_frames=124,
        short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22,
        overlap_frames=39, first_last_images="own_window", hard_cuts=True, clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ReferenceToVideo.execute(c, prompt, W, H, N, "match", FakeVAE(), None,
        {"ref_image_%d" % i: im for i, im in enumerate(imgs)}, None, None, None).result[:2]
    full = pos[0][1]["minimax_refs"]
    seen = []
    orig_pc = hw.piece_conds

    def spy(conds, k0, k1, *a, **kw):
        out = orig_pc(conds, k0, k1, *a, **kw)
        if kw.get("text", True):
            seen.append((k0, [b["latent"] for b in out["positive"][0].get("minimax_refs") or []]))
        return out
    hw.piece_conds = spy
    n0 = len(log)
    try:
        run(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))
    finally:
        hw.piece_conds = orig_pc
    texts = [e[0] for e in log[n0:]]
    items = [e[2] for e in log[n0:]]
    want = [[1, 4], [2, 4], [1, 3, 4]]
    ok = len(texts) == 3 and len(full) == 4
    for k in range(3):
        keep = want[k]
        ok &= len(items[k]) == len(keep) and all(torch.equal(items[k][j]["data"], log[0][2][n - 1]["data"])
                                                   for j, n in enumerate(keep)) if len(log[0][2]) == 4 else True
        blocks = [b for k0, b in seen if b is not None]
        ok &= len(seen) >= 3
        tags = sorted({int(n) for n in hw.PICTURE_TAG.findall(texts[k])})
        ok &= tags == list(range(1, len(keep) + 1))
    ok &= "the father" in texts[0] and "the mother" not in texts[0] and "the son" not in texts[0]
    ok &= "<Picture 2> is the room" in texts[0] and "the mother from <Picture 1>" in texts[1]
    ok &= "<Picture 1> and <Picture 2>" not in texts[2] and "<Picture 2> and <Picture 1> at the table" in texts[2]
    by_window = {}
    for k0, b in seen:
        by_window.setdefault(k0, b)
    starts = sorted(by_window)
    for k, k0 in enumerate(starts[:3]):
        b = by_window[k0]
        ok &= len(b) == len(want[k]) and all(torch.equal(b[j], full[n - 1]["latent"]) for j, n in enumerate(want[k]))
    check("hard_cuts references: shot 1 gets pictures 1+4, shot 2 gets 2+4, shot 3 gets 1+3+4 (the room is shared), "
          "renumbered from <Picture 1> in each shot's prompt, other characters' sentences left out", bool(ok))
    print("    shot prompts:", [t.split("\n")[0][:90] for t in texts])


def test_auto_windows(model):
    # lines at 0, 3 s, 4 s (1 s line), 4.4 s (too short: joins the next), 9 s (long: 9-20 s); 481 frames, max 124
    T = hw.tokens_for_frames(481)
    lines = [72, 96, 106, 216]
    w = hw.plan_auto_windows(T, lines, 124, 22)
    ends = [hw.frames_for_tokens(a + b) for a, b in w]
    ok = w[0][0] == 0 and w[-1][0] + w[-1][1] == T and all(a % 5 == 0 for a, _ in w)
    ok &= all(b <= hw.tokens_for_frames(124) for _, b in w)
    for f in lines:
        # every line starts in the new frames of exactly one window (after the previous window's end)
        holders = [k for k, (a, b) in enumerate(w) if (ends[k - 1] if k else 0) <= f < ends[k]]
        ok &= len(holders) == 1
    ok &= ends[0] <= 72 and ends[0] > 50          # window 1 is the first line only (0-3 s)
    ok &= sum(1 for e in ends if e > 216) >= 2    # the 9-20 s line is split into windows
    ok &= not any(96 <= hw.frames_for_tokens(a) and e <= 106 for (a, _), e in zip(w, ends))   # 4.0-4.4 s has no own window
    check("auto_windows planning: one window per line, short lines get short windows, a line longer than "
          "window_frames is split, a line under 17 frames joins the next: {}".format(
              [(hw.frames_for_tokens(a), e - 1) for (a, _), e in zip(w, ends)]), ok)
    # through the node: each window is told its own line
    W, H, N = 384, 256, 243
    sched = "0s: he walks in\n2.5s: he sits down\n4s: he looks out of the window\n8s: he waves"
    log = []
    m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule=sched, continuous_shot=True, window_frames=124,
        short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22,
        overlap_frames=39, first_last_images="own_window", auto_windows=True, clip=GenClip(log)).result
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A street.", W, H, N).result[:2]
    n0 = len(log)
    out, pieces = sample_pieces(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))
    texts = [e[0] for e in log[n0:]]
    acts = ["walks in", "sits down", "looks out", "waves"]
    told = [[a for a in acts if a in t] for t in texts]
    ok = len(pieces) == len(texts) == 4 and told == [acts[max(0, k - 1):k + 1] for k in range(4)]
    ok &= bool(torch.isfinite(out[0]).all())
    for k in range(1, 4):       # the line before it only for the 22 carried frames, then its own
        tl = [x for x in texts[k].splitlines() if x.startswith("[")]
        ok &= len(tl) == 2 and tl[0].startswith("[0s-0.9s]") and acts[k - 1] in tl[0] and tl[1].startswith("[0.9s-") and acts[k] in tl[1]
    for p_ in pieces[1:]:
        ok &= p_["mask"] is not None and bool((p_["mask"][0][:, :, :hw.tokens_for_frames(22)] == 0).all())
    check("auto_windows through Long Generation: 4 lines -> 4 windows, each told the action in its carried frames, then its own line: "
          "{}".format(told), bool(ok))


def longgen_v2(model, clip=None, **kw):
    args = {i.id: i.default for i in pack.MiniMaxH3LongGenerationV2.define_schema().inputs if i.id not in ("model", "clip", "vae")}
    args.update(kw)
    return pack.MiniMaxH3LongGenerationV2.execute(model, clip=clip, **args).result


def wrapper_of(m):
    return [w for w in m.wrappers[comfy.patcher_extension.WrappersMP.OUTER_SAMPLE].values()][0][0]


def test_late_join():
    ok = [hw.snap_late(s) for s in (3.0, 11.5, 2.99, 3.1, 2.9)] == [73, 277, 72, 74, 70]
    # every line time: the window before the line is not told it, exactly one window is told it for new frames
    T, carry = hw.tokens_for_frames(328), 22
    shorter = 0
    for hundredths in range(100, 1250):
        s = hundredths / 100
        entries = [(0.0, None, "he walks"), (s, None, "he says: <d>[English] Hello.</d>")]
        plans = {}
        for late in (False, True):
            f = hw.snap_late(s) if late else int(round(s * 24))
            w = hw.plan_auto_windows(T, [f], 328, carry)
            plans[late] = w
            ends = [0] + [hw.frames_for_tokens(a + b) for a, b in w]
            told = [k for k, (a, b) in enumerate(w) if any("Hello" in x and "goes on" not in x for x in hw.window_timeline(
                entries, hw.frames_for_tokens(a) / 24, ends[k + 1] / 24, ends[k] / 24, 16 / 24, None, 0.0, True))]
            ok &= len(told) == 1
        end = lambda w: hw.frames_for_tokens(w[0][1])
        moved = plans[True] != plans[False]
        shorter += moved
        ok &= not moved or (end(plans[True]) == end(plans[False]) + 17 and 0 < end(plans[True]) - s * 24 <= 1.0 + 1e-6)
    ok &= shorter > 0
    check("late_join: a line one frame before a possible join starts there ({} of 1150 line times move), and every line is "
          "still told to exactly one window".format(shorter), bool(ok))


def test_auto_times():
    A, B, C = "he walks down the alley", "he says: <d>[English] One two three four five six seven eight nine ten.</d>", "he kneels"
    ok = hw.untimed_lines("Timeline:\n# note\n" + A + "\n\n" + B) == [A, B]
    ok &= all(hw.untimed_lines(t) is None for t in ("", "0s: a\nb", "a\n[2s-3s] b", "a\n3s: b"))
    ok &= hw.untimed_prompt("Dark alley.\n\nTimeline:\n" + A + "\n" + C) == ("Dark alley.", [A, C])
    ok &= all(hw.untimed_prompt(t) is None for t in ("Dark alley.\n" + A, "Dark.\nTimeline:\n[0s-2s] a\nb",
                                                     "Dark.\nTimeline:\n5s: a", "Dark.\nTimeline:\n"))
    ok &= [hw.spoken_words(t) for t in (A, B, "\u201cI don't know\u201d", "<d>[Chinese] \u4f60\u597d\u5417\u5440</d>")] == [0, 10, 3, 2]
    check("automatic timing: only lines without any time, in prompt_schedule or under Timeline:, are timed", bool(ok))
    for start, end in ((0, 328), (0, 107), (90, 481), (90, 340)):
        for lines in ([A], [A, C], [A, B, C], [B, B], [A, B, C, A, C]):
            e = hw.auto_times(lines, start, end)
            f = [round(x[0] * 24) for x in e]
            ok &= f[0] == start and round(e[-1][1] * 24) == end and [x[2] for x in e] == lines
            ok &= all(b - a >= 17 and b % 17 == 5 for a, b in zip(f, f[1:])) and end - f[-1] >= 17
            ok &= all(abs(x[1] - y[0]) < 1e-9 for x, y in zip(e, e[1:]))
    e = hw.auto_times([A, B, C], 0, 328)
    ok &= 4.6 <= e[1][1] - e[1][0] <= 5.4 and abs((e[0][1] - e[0][0]) - (e[2][1] - e[2][0])) <= 0.75
    ok &= round(hw.auto_times([A, C], 0, 243, joins=[107, 192])[1][0] * 24) == 107      # 121.5: the join 107 is near
    crowded = hw.auto_times([A] * 9, 0, 56)
    ok &= len(crowded) == 9 and all(x[0] <= y[0] for x, y in zip(crowded, crowded[1:]))
    check("automatic timing: lines fill the video in order, start on the 17k+5 grid, speech gets the time its words "
          "need: {}".format([(round(a, 2), round(b, 2)) for a, b, _ in e]), bool(ok))


def test_auto_times_sampling(model):
    W, H = 384, 256
    acts = ["he walks in", "he sits down", "he waves"]

    def go(prompt, N, m, c, log):
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), prompt, W, H, N).result[:2]
        text, n0 = pos[0][1][hw.TEXT_SOURCE]["text"], len(log)
        out, pieces = sample_pieces(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 1))
        return [e[0] for e in log[n0:]], bool(torch.isfinite(out[0]).all()) and pos[0][1][hw.TEXT_SOURCE]["text"] == text
    box, runs = "A street.\n\nTimeline:\n" + "\n".join(acts), {}
    for name, prompt, sched in (("box", box, ""), ("schedule", "A street.", "\n".join(acts)), ("both", box, "\n".join(acts))):
        log = []
        m, c = longgen_v2(model, GenClip(log), prompt_schedule=sched, carry_prefix_frames=22)
        runs[name], good = go(prompt, 243, m, c, log)
        again, good2 = go(prompt, 192, m, c, log)          # the same node, another length: timed anew
        ok = good and good2 and len(again) == len(runs[name]) == 3 and again != runs[name]
        ok &= all(acts[k] in runs[name][k] and t.startswith("A street.\n\nTimeline:\n[") for k, t in enumerate(runs[name]))
        ok &= all(len([x for x in t.splitlines() if x.startswith("[")]) == len(t.split("Timeline:\n")[1].split("\n\n")[0].splitlines()) for t in runs[name])
        if not ok:
            break
    ok = ok and runs["box"] == runs["schedule"] == runs["both"]
    check("automatic timing through Long Generation: the same windows and prompts from both boxes, one window per line, "
          "timed anew for another length", bool(ok))
    log = []
    m = longgen(model, prompt_schedule="\n".join(acts), clip=GenClip(log), window_frames=124)
    ok = wrapper_of(m).auto_time is None and wrapper_of(m).schedule == [(0.0, None, "\n".join(acts))]
    check("automatic timing: the OLD node still reads lines without times as one action", bool(ok))


def test_long_generation_v2(model):
    old, new = pack.MiniMaxH3LongGeneration.define_schema(), pack.MiniMaxH3LongGenerationV2.define_schema()
    names = [i.id for i in new.inputs]
    dflt = {i.id: getattr(i, "default", None) for i in new.inputs}
    ok = names == ["model", "clip", "vae", "prompt_schedule", "window_mode", "max_window_frames", "window_frames",
                   "short_final_window", "min_final_window_frames", "carry_mode", "carry_prefix_frames", "overlap_frames",
                   "continuous_shot", "hard_cuts", "memory_frames", "voice_memory", "first_last_images", "keystone",
                   "keystone_strength", "keystone_step", "skip_tail", "look_lock", "audio_fade_frames"]
    ok &= dflt["window_mode"] == "Auto" and dflt["max_window_frames"] == 124
    ok &= all(getattr(i, "default", None) == dflt[i.id] for i in old.inputs if i.id != "auto_windows")
    ok &= (old.node_id, old.display_name) == ("MiniMaxH3LongGeneration", "Minimax H3 Long Generation OLD (mo-akkakk)")
    ok &= (new.node_id, new.display_name) == ("MiniMaxH3LongGenerationV2", "Minimax H3 Long Generation (mo-akkakk)")
    check("Long Generation: the new node's settings in their order, same defaults as the OLD one", bool(ok))

    other = dict(prompt_schedule="0s: a", carry_mode="carry_frames", carry_prefix_frames=22, overlap_frames=56,
                 continuous_shot=False, hard_cuts=True, memory_frames=2, voice_memory=True, first_last_images="all_windows",
                 keystone=True, keystone_strength="strong", keystone_step=3, skip_tail=True, look_lock=True, audio_fade_frames=7)
    same = lambda a, b, but=(): all(a[k] == b[k] for k in a if k not in but)
    man = vars(wrapper_of(longgen_v2(model, window_mode="Manual", max_window_frames=22, window_frames=90,
                                     short_final_window=True, min_final_window_frames=39, **other)[0]))
    ref = vars(wrapper_of(longgen(model, window_frames=90, short_final_window=True, min_final_window_frames=39, **other)))
    ok = same(man, ref, ("late_join", "auto_time")) and man["late_join"] and not ref["late_join"]
    auto = vars(wrapper_of(longgen_v2(model, window_mode="Auto", max_window_frames=90, window_frames=22,
                                      short_final_window=True, min_final_window_frames=39, **other)[0]))
    ref = vars(wrapper_of(longgen(model, window_frames=90, auto_windows=True, **other)))
    ok &= same(auto, ref, ("late_join", "window_setting", "auto_time")) and auto["window_setting"] == "max_window_frames"
    check("Long Generation: every setting of the new node does what it does on the OLD one; Auto ignores the Manual "
          "settings and the other way round", bool(ok))
    try:
        longgen_v2(model, max_window_frames=39)
        ok = False
    except ValueError as e:
        ok = "max_window_frames (39)" in str(e)
    check("Long Generation Auto: a prefix as long as max_window_frames is refused, naming that setting", ok)

    W, H, N = 384, 256, 192
    sched = "0s: he walks in\n3s: he sits down\n5.5s: he waves"
    runs = {}
    for name in ("old", "auto", "manual", "none"):
        log = []
        kw = dict(prompt_schedule="" if name == "none" else sched, carry_prefix_frames=22)
        if name == "old":
            args = dict(short_final_window=False, min_final_window_frames=22, carry_mode="prefix", overlap_frames=39,
                        continuous_shot=True, window_frames=124, auto_windows=True, clip=GenClip(log), **kw)
            m, c = pack.MiniMaxH3LongGeneration.execute(model, **args).result
        else:
            m, c = longgen_v2(model, GenClip(log), window_mode="Manual" if name == "manual" else "Auto", **kw)
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A street.", W, H, N).result[:2]
        n0 = len(log)
        out, pieces = sample_pieces(m, pos, lat, comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2))
        runs[name] = ([e[0] for e in log[n0:]], len(pieces), bool(torch.isfinite(out[0]).all()))
    first = lambda name: [x for x in runs[name][0][0].splitlines() if x.startswith("[")]
    second = lambda name: [x for x in runs[name][0][1].splitlines() if x.startswith("[")]
    ok = all(r[2] and r[1] == len(r[0]) for r in runs.values())
    ok &= len(first("auto")) == 1 and first("auto")[0].startswith("[0s-3s]") and first("old")[0].startswith("[0s-2.3s]")
    ok &= second("auto")[-1].startswith("[0.9s-") and "sits down" in second("auto")[-1]
    ok &= runs["manual"][1] == runs["none"][1] == 2     # both 124-frame windows; Auto without a timeline too
    check("Long Generation: a line at 3 s starts its window at 3.04 s in the new node, at 2.33 s in the OLD one; Auto "
          "without a timeline uses windows of max_window_frames: {} {}".format(first("old"), first("auto")), bool(ok))


def test_hard_cuts_first_last(model):
    """hard_cuts with Image to Video: the pictures are its first / last image, not references that a shot can be given
    or not, so no sentence or line that names one is left out."""
    W, H, N = 384, 256, 175
    first, last = torch.full((1, H, W, 3), 0.2), torch.full((1, H, W, 3), 0.8)
    prompt = ("The man from <Picture 1> in a snowy street.\n[0s-3s] [Shot 1] He walks like in <Picture 1>.\n"
              "[3s-5s] [Shot 2] Hard cut to his hands.\n[5s-7.3s] [Shot 3] Hard cut to the bakery from <Picture 2>.")
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 1)
    ok = True
    for images in ({"first_frame": first, "last_frame": last}, {"first_frame": first}, {}):
        log = []
        m, c = pack.MiniMaxH3LongGeneration.execute(model, prompt_schedule="", continuous_shot=True, window_frames=124,
            short_final_window=False, min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=22,
            overlap_frames=39, first_last_images="own_window", hard_cuts=True, clip=GenClip(log)).result
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), prompt, W, H, N, **images).result[:2]
        n0 = len(log)
        run(m, pos, lat, sigmas)
        texts = [e[0] for e in log[n0:]]
        ok &= len(texts) == 3 and all(t.startswith("The man from <Picture 1> in a snowy street.") for t in texts)
        ok &= all("Timeline:\n[0s-" in t for t in texts) and "like in <Picture 1>" in texts[0]
        ok &= "bakery from <Picture 2>" in texts[-1] and "bakery" not in texts[0] + texts[1]
        ok &= [len(e[1]) for e in log[n0:]] == [int("first_frame" in images), 0, int("last_frame" in images)]
    check("hard_cuts with Image to Video (first and last image, first only, none): every window keeps the scene and its "
          "own line, <Picture N> as written", bool(ok))


DINNER = ("<Picture 1> is the father. <Picture 2> is the mother. <Picture 3> is the son.\n\nA dining room at night.\n\n"
          "[0s-1s] The family from <Picture 1>, <Picture 2> and <Picture 3> eating dinner.\n"
          "[0s-3.5s] [Shot 2] Close-up of the father from <Picture 1>. <Subject 1> (S1) says, <d>[English] Not anymore.</d>\n"
          "[3.5s-7s] [Shot 3] Hard cut. Close-up of the mother from <Picture 2>. <Subject 2> (S2) says, <d>[English] Our home.</d>\n"
          "[7s-10.1s] [Shot 4] Hard cut. Close-up of the son from <Picture 3>. <Subject 3> (S3) says, <d>[English] Anyone?</d>\n"
          "[10.1s-13.6s] [Shot 5] Hard cut. Close-up of the father from <Picture 1>. <Subject 1> (S1) says, <d>[English] Enough.</d>")


def test_memory_planning():
    ents = hw.split_timeline(DINNER)[1]
    total = 328
    ok = hm.line_spans(ents, total) == [(0, 24), (24, 84), (84, 168), (168, 242), (242, 326)]
    cands = hm.still_candidates(ents, total)
    ok &= cands == [(0, {1, 2, 3}), (10, {1}), (30, {2}), (55, {3}), (75, {1})]
    ok &= all(t % 5 == 0 for t, _ in cands) and hm.still_candidates([], total) == [(0, set())]
    check("memory stills: the opening frame and the first clean still of each later line, on one-frame latents", ok)
    ok = hm.pick_stills(cands, 3, 35, 47, {3}) == [0]                       # the son: no close-ups of his parents
    ok &= hm.pick_stills(cands, 3, 60, 72, {1}) == [0, 10]                  # the father again: his own close-up too
    ok &= hm.pick_stills(cands, 2, 60, 72, set()) == [0, 55]                # no pictures named: opening + newest
    ok &= hm.pick_stills(cands, 1, 60, 72, {1}) == [0] and hm.pick_stills(cands, 0, 60, 72, {1}) == []
    ok &= hm.pick_stills(cands, 3, 30, 47, set()) == [0, 10]                # the one at 30 is carried in already
    check("memory stills: opening first, then the newest; carried ones and stills of other people only are left out", ok)
    ok = hm.speakers("<Subject 2> (S2) looks at <Subject 1> and says, <d>x</d> then <d>y</d>") == [2]
    ok &= hm.speakers("(S1) says <d>a</d> <Subject 2> says <d>b</d>") == [1, 2] and hm.speakers("he waves") == []
    ok &= hm.given_voices("<Audio 1> is the voice of <Subject 2>. <Subject 1> is tall.") == {2}
    tk = hw.audio_ticks
    bank = hm.voice_bank(ents, total, [73, 73, 158, 243, 328], tk)
    ok &= bank == {1: (tk(24), tk(73), 73), 2: (tk(84), tk(158), 158), 3: (tk(168), tk(242), 242)}
    ok &= hm.pick_voices(bank, [1], 243, 204, tk) == [(1, 40, 122)] and hm.pick_voices(bank, [3], 158, 119, tk) == []
    ok &= hm.pick_voices(bank, [1], 243, 204, tk, used_clips=3) == []
    long = {n: (0, 600, 360) for n in (1, 2, 3, 4)}
    got = hm.pick_voices(long, [1, 2, 3, 4], 400, 380, tk)
    ok &= len(got) == 3 and sum(b - a for _, a, b in got) == 600
    check("memory voices: a speaker's first line alone of 2 s or more, only for people who spoke before; at most 3 "
          "clips and 15 s together", bool(ok))


def test_memory_timing():
    ents = hw.split_timeline(DINNER)[1]
    ws, we, new = 119 / 24, 243 / 24, 158 / 24
    before = hw.window_timeline(ents, ws, we, new)
    after = hw.window_timeline(ents, ws, we, new, 16 / 24)
    ok = before[0].startswith("[2s-5.1s]") and after[0].startswith("[1.6s-5.1s]") and len(after) == len(before)
    far = hw.window_timeline([(0, 1, "a"), (9, 12, "b")], 5, 12, 6, 16 / 24)
    ok &= far == ["[4s-7s] b"]
    check("auto_windows timing: a line up to 16 frames after its window's new frames starts with them; a later one "
          "keeps its time", ok)


def test_split_line():
    """auto_windows, a line longer than window_frames: the windows after the first are told that the shot goes on."""
    text = ("<Picture 1> is the father. <Picture 2> is the mother.\n[0s-1s] The family is eating.\n"
            "[0s-3.5s] Close-up of the father from <Picture 1>. <Subject 1> (S1) says, <d>[English] Not anymore.</d>\n"
            "[3.5s-8s] Hard cut. Close-up of the mother from <Picture 2>. <Subject 2> (S2) says, <d>[English] Our home.</d>\n"
            "[8s-10s] Close-up of the son.")
    T = hw.tokens_for_frames(243)

    def go(prompt, window, auto=True, frozen=0, T=T, ov=39):
        lines = [round(s * 24) for s, _, _ in hw.split_timeline(prompt)[1][1:]]
        windows = hw.plan_auto_windows(T, lines, window, ov) if auto else hw.plan_windows(T, window, ov)
        w = hw.WindowsWrapper(window, ov, True, 0, 0, 0, False, schedule=[], carry_mode="prefix", auto_windows=auto)
        said, orig = [], hw.logging.warning
        hw.logging.warning = lambda m, *a: said.append(m)
        try:
            gen = w.generation_state(windows, {"positive": [{hw.TEXT_SOURCE: {"text": prompt, "items": []}}]}, T, frozen)
        finally:
            hw.logging.warning = orig
        F = hw.frames_for_tokens
        return [gen["compose"](prompt, F(a), F(a + b) - F(a)) for a, b in windows], said
    told, said = go(text, 124)
    ok = len(told) == 4 and "Our home" in told[1] and "goes on" not in told[0] + told[1] + told[3]
    ok &= ("Timeline:\n[1.6s-3s] The same shot goes on without a cut, with the same framing and only the people already in "
           "it. It still shows: Close-up of the mother from <Picture 2>. Nobody speaks.") in told[2]
    ok &= "Our home" not in told[2] and "Hard cut" not in told[2].split("Timeline:")[1]
    ok &= len(said) == 1 and "window_frames 158 keeps it whole" in said[0]
    check("auto_windows: the second part of a split line is told that the shot goes on without speech, and the console "
          "names the window_frames that keeps it whole", ok, "" if ok else "{} {}".format(told, said))
    told, said = go(text, 158)
    check("auto_windows: with that window_frames the line stays whole and nothing is added",
          len(told) == 3 and not said and not any("goes on" in t for t in told))
    # only auto_windows; lines kept by an Extend Video clip, and time that no line covers, are as before
    ok = not any("goes on" in t for t in go(text, 124, auto=False)[0])
    ok &= not any("walks" in t for t in go("Scene.\n[0s-3s] He walks.", 124, frozen=39)[0])
    # frames 0-84 are kept (3.54 s) and the line is written at 3.5 s: told right after them, and its later windows go on
    kept = ("Scene.\n[0s-3.5s] Already made.\n[3.5s-6.9s] Close-up of her. She says, <d>Our home.</d>\n"
            "[6.9s-7.8s] The same close-up. She says, <d>Not selling.</d>")
    told, said = go(kept, 56, frozen=85, ov=5)
    have = [("Our home" in t, "goes on" in t, "Not selling" in t) for t in told]
    first = [k for k, h in enumerate(have) if h[0]]
    ok &= len(first) == 1 and have[first[0] + 1] == (False, True, False) and len(said) == 1
    ok &= not any("Already made" in t and "goes on" in t for t in told)
    ok &= sum("goes on" in t for t in go("Scene.\n[0s-4s] He walks.", 90)[0]) == 1
    told, said = go("Scene.\n[0s-10s] He walks along the street", 90)
    ok &= not said and len(told) > 2 and all("It still shows: He walks along the street. Nobody" in t for t in told[1:])
    ok &= hw.going_on_text("The mother from <Picture 2> says, \"Hi. Yes!\"").endswith("It still shows: <Picture 2>. Nobody speaks.")
    ok &= "shows: a close-up of her. Nobody" in hw.going_on_text(
        "The shot opens directly on a close-up of her. She puts her fork down. She says, <d>a</d> She nods.")
    ok &= hw.going_on_text("she says <d>a</d>").endswith("already in it. Nobody speaks.")
    check("auto_windows: a long line without speech goes on too; fixed windows, frozen clips and lines that ended are "
          "as before", ok, "" if ok else str(told))


def test_place_lines():
    def P(text, kept=85 / 24, end=187 / 24, **k):
        return [round(s, 2) for s, _, _ in hw.place_lines(hw.parse_schedule(text), kept, end, **k)]
    ok = P("[0s-3.5s] a\n[3.4s-7s] b\n[7s-7.8s] c") == [0, 3.54, 7]          # a little early: moved
    ok &= P("[0s-3s] a\n[3s-3.8s] b\n[3.8s-7s] c") == [0, 3, 3.8]             # mostly in the kept part: stays there
    ok &= P("[2s-7s] a") == [3.54] and P("[5s-7s] a") == [3.54]               # the first line, by its written time
    ok &= P("[0s-3s] a") == [0] and P("[0s-10s] a") == [0]                    # 4.25 of 10 s is not most of it
    ok &= P("0s: a\n3.2s: b\n3.4s: c") == [0, 3.2, 3.54]                      # no end: until the next line, or the gap's end
    ok &= P("[0s-3s] a\n[7.5s-10s] b") == [0, 7.5]
    ok &= P("2s: a\n3s: b", 0.0, 10.0) == [0, 3]                              # nothing kept: as before
    ok &= P("0s: a\n3.4s: cut: b", shots=[(25, 1)]) == [0, 3.4]               # a cut stays where it is
    mask = torch.ones(1, 1, 72, 4, 4)
    ok &= hw.kept_gap(mask) == (0, 243)
    mask[:, :, :25] = 0
    mask[:, :, 55:] = 0
    ok &= hw.kept_gap(mask) == (85, 187)
    check("kept footage: a line that starts before the gap but lies mostly in it is moved to its start; the others stay", ok)


def test_kept_footage(model):
    """Through the node: frames 0-84 and 187-242 are kept, the timeline is for the gap."""
    W, H, N = 256, 128, 243
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 1)

    def told(lines, **kw):
        log = []
        args = dict(prompt_schedule="", continuous_shot=False, window_frames=90, short_final_window=False,
                    min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=5, overlap_frames=39,
                    first_last_images="own_window", auto_windows=True)
        args.update(kw)
        m, c = pack.MiniMaxH3LongGeneration.execute(model, clip=GenClip(log), **args).result
        pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), "A room.\n" + lines, W, H, N).result[:2]
        v, a = lat["samples"].unbind()
        mv, ma = torch.ones_like(v[:, :1]), torch.ones_like(a[:, :1])
        mv[:, :, :25] = 0
        mv[:, :, 55:] = 0
        n0 = len(log)
        run(m, pos, dict(lat, noise_mask=comfy.nested_tensor.NestedTensor((mv, ma))), sigmas)
        return [e[0] for e in log[n0:]]
    home = "She says, <d>Our home.</d>"
    early = told("[0s-3.5s] The start.\n[3.4s-7s] " + home + "\n[7s-7.8s] She nods.")
    exact = told("[0s-3.5s] The start.\n[3.55s-7s] " + home + "\n[7s-7.8s] She nods.")
    ok = early == exact and all(sum(x in t for t in early) == n for x, n in (("Our home", 1), ("nods", 1), ("The start", 0)))
    results = [early, exact]
    for lines, kw in (("[3.4s-7.8s] " + home, {}), ("[0s-3.5s] The start.\n[3.4s-7s] " + home, {"auto_windows": False}),
                      ("[0s-3.5s] The start.\n[3.4s-7s] " + home, {"memory_frames": 2, "voice_memory": True})):
        results.append(told(lines, **kw))
        ok &= sum("Our home" in t for t in results[-1]) == 1
    check("kept footage through Long Generation: a line written 0.14 s early is told once, as if it were on time; also as "
          "the only line, with fixed windows and with memory", ok, "" if ok else str(results))


def test_silent_lines():
    """Fixed windows: a silent line goes to every window it runs through, a spoken one only to the window it starts in."""
    F, T = hw.frames_for_tokens, hw.tokens_for_frames(328)

    def prompts(text, auto=False, frozen=0, shots=(), hard=False, carry=5, window=90):
        w = hw.WindowsWrapper(window, carry, True, 0, 0, 0, False, schedule=[], carry_mode="prefix", auto_windows=auto, hard_cuts=hard)
        cut_at = set()
        if hard:
            shots = hw.plan_shots(hw.split_timeline(text)[1], T)
            starts = [round(s * 24) for s, _, _ in hw.split_timeline(text)[1][1:]] if auto else None
            windows, cut_at = hw.plan_shot_windows(T, shots, window, carry, auto_lines=starts)
        elif auto:
            windows = hw.plan_auto_windows(T, [round(s * 24) for s, _, _ in hw.split_timeline(text)[1][1:]], window, carry)
        else:
            windows = hw.plan_windows(T, window, carry)
        conds = {"positive": [{hw.TEXT_SOURCE: {"text": text, "items": []}}]}
        gen = w.generation_state(windows, conds, T, frozen, shots, cut_at)
        return [gen["compose"](text, F(a), F(a + b) - F(a)) for a, b in windows]

    def told(text, word, **kw):
        return [word in p for p in prompts(text, **kw)]
    base = "An alley.\n[0s-3s] He walks.\n[3s-6s] Footsteps.\n[6s-7.5s] A foot lands.\n[7.5s-13.7s] "
    titan = base + "The camera tilts up the titan."
    p = prompts(titan)                       # windows 0-89, 85-174, 170-259, 238-327
    ok = "[0s-0.4s] A foot lands.\n[0.4s-3.8s] The camera tilts" in p[2] and "[0s-3.8s] The camera tilts" in p[3]
    ok &= told(titan, "foot lands") == [False, True, True, False] and told(titan, "tilts") == [False, False, True, True]
    for words in ('He says, <d>Run.</d>', 'He says "run".', "He whispers to run.", "He is telling them to run."):
        ok &= told(base + "The titan. " + words, "titan") == [False, False, True, False]
    ok &= not any(hw.has_speech(x) for x in ("A deep growl; the man's breathing stops.", "He walks on. Nobody speaks.",
                                             "She doesn't say anything.", "He stops talking.", "He walks without speaking."))
    ok &= all(hw.has_speech(x) for x in ("He never speaks to her, then says hello.", "\u201cRun\u201d", "They are talking."))
    ok &= not any(told(titan, "He walks", frozen=90)) and told(titan, "tilts", frozen=90)[2:] == [True, True]   # kept footage
    cut = "An alley.\n[0s-7s] He walks.\n[7s-13.7s] Hard cut to a wide shot."
    q = prompts(cut, hard=True)
    n = sum("He walks" in x for x in q)
    ok &= n > 1 and all(("He walks" in x) != ("wide shot" in x.lower()) for x in q) and len(q) > n + 1
    auto = prompts(titan, auto=True)
    # auto_windows: a silent line before a join is told for the carried frames only, then the window's own line
    ok &= sum("goes on" in x for x in auto) >= 1
    p2 = prompts(titan, auto=True, carry=22, window=73)      # windows 0-55, 34-106, 85-140, 119-174, 153-225 ...
    ok &= "Timeline:\n[0s-0.9s] A foot lands.\n[0.9s-3s] The camera tilts" in p2[4]
    ok &= "Timeline:\n[0s-0.9s] Footsteps.\n[0.9s-2.3s] The same shot goes on" in p2[2]
    ok &= "Timeline:\n[0s-0.9s] Footsteps.\n[0.9s-2.3s] A foot lands." in p2[3]
    for words in ("He says, <d>Run.</d>", "He whispers to run."):
        spoken = prompts(titan.replace("A foot lands.", "A foot lands. " + words), auto=True, carry=22, window=73)
        ok &= sum(words in x for x in spoken) == 1 and "Timeline:\n[0.9s-3s] The camera tilts" in spoken[4]
    ok &= not any("He walks" in x for x in prompts(titan, auto=True, frozen=90, carry=22, window=73))
    both = prompts(cut, auto=True, hard=True, carry=22, window=73)
    ok &= all(("He walks" in x) != ("wide shot" in x.lower()) for x in both)
    check("silent lines: told to every window they run through, spoken lines to one only; not across a hard cut, not for "
          "kept footage; auto_windows: for the carried frames only", bool(ok))


def test_no_lost_lines():
    """Wherever a line starts, some window is told it, and only one: also when it starts right at a window join."""
    F, lost, twice, n = hw.frames_for_tokens, [], [], 0
    for frames, auto, ov in ((243, False, 39), (243, True, 39), (362, False, 22), (362, True, 22)):
        T, total = hw.tokens_for_frames(frames), frames / 24
        for k in range(50, int(total * 100) - 60):
            s = k / 100
            text = "Scene.\n[0s-{0}s] aaa\n[{0}s-{1:.2f}s] bbb".format(s, total).replace("bbb", "bbb <d>Hi.</d>")
            w = hw.WindowsWrapper(124, ov, True, 0, 0, 0, False, schedule=[], carry_mode="prefix", auto_windows=auto)
            windows = hw.plan_auto_windows(T, [round(s * 24)], 124, ov) if auto else hw.plan_windows(T, 124, ov)
            conds = {"positive": [{hw.TEXT_SOURCE: {"text": text, "items": []}}]}
            level, hw.logging.root.level = hw.logging.root.level, 50
            try:
                gen = w.generation_state(windows, conds, T)
            finally:
                hw.logging.root.level = level
            told = sum(any("bbb" in x and "goes on" not in x for x in gen["compose"](text, F(a), F(a + b) - F(a)).splitlines())
                       for a, b in windows)
            n += 1
            lost += [(frames, auto, s)] if told == 0 else []
            twice += [(frames, auto, s)] if told > 1 else []
    check("timeline: a spoken line is told to exactly one window at each of {} start times, fixed and auto windows".format(n),
          not lost and not twice, "lost {} twice {}".format(lost[:5], twice[:5]) if lost or twice else "")


def test_memory(model):
    W, H, N = 384, 256, 328
    imgs = {"ref_image_%d" % i: torch.full((1, 128, 192, 3), v) for i, v in enumerate((0.1, 0.4, 0.7))}
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)

    def go(prompt=DINNER, vae=None, clip_on=True, ref_audios=None, audio_vae=None, **kw):
        log, seen = [], {}
        args = dict(prompt_schedule="", continuous_shot=False, window_frames=260, short_final_window=False,
                    min_final_window_frames=22, carry_mode="prefix", carry_prefix_frames=39, overlap_frames=39,
                    first_last_images="own_window", auto_windows=True)
        args.update(kw)
        m, c = pack.MiniMaxH3LongGeneration.execute(model, clip=GenClip(log), vae=vae, **args).result
        pos, lat = h3.MiniMaxH3ReferenceToVideo.execute(c if clip_on else GenClip([]), prompt, W, H, N, "match", FakeVAE(),
                                                         audio_vae, imgs, None, None, ref_audios).result[:2]
        orig = hw.piece_conds

        def spy(conds, k0, k1, *a, **k):
            out = orig(conds, k0, k1, *a, **k)
            seen[k0] = out["positive"][0].get("minimax_refs") or []      # the last call is the one that is sampled
            return out
        hw.piece_conds = spy
        n0 = len(log)
        try:
            out, pieces = sample_pieces(m, pos, lat, sigmas)
        finally:
            hw.piece_conds = orig
        return out, pieces, log[n0:], [seen[k] for k in sorted(seen)]

    base, _, blog, bseen = go()
    ok = len(blog) == len(bseen) == 4 and all(len(b) == 3 for b in bseen)
    out, pieces, log, seen = go(vae=FakeVAE(), memory_frames=3, voice_memory=True)
    # windows: opening + father, mother, son, father again
    ok &= len(log) == len(pieces) == 4 and bool(torch.isfinite(out[0]).all())
    kinds = [[b["kind"] for b in s] for s in seen]
    ok &= kinds == [["image"] * 3, ["image"] * 4, ["image"] * 4, ["image"] * 5 + ["audio"]]
    ok &= all(torch.equal(s[3]["latent"], out[0][:, :, 0:1].float().cpu()) for s in seen[1:])
    ok &= torch.equal(seen[3][4]["latent"], out[0][:, :, 10:11].float().cpu())
    ok &= torch.equal(seen[3][5]["audio_latent"], out[1][..., 40:122].float().cpu()) and seen[3][5]["ref_audio_t"] == 82
    texts, items = [e[0] for e in log], [[i["type"] for i in e[2]] for e in log]
    ok &= items == kinds and texts[0] == blog[0][0]
    ok &= "<Picture 4> is an earlier moment" in texts[1] and "<Picture 4> and <Picture 5> are earlier" in texts[3]
    ok &= "<Audio 1> is the voice timbre reference for <Subject 1>'s voice (S1)" in texts[3] and "<Audio" not in texts[2]
    ok &= texts[2].index("is the son.") < texts[2].index("<Picture 4>") < texts[2].index("A dining room")
    check("memory: each window after the first gets the opening still, the father his own close-up and voice when he "
          "speaks again; numbered after the user's pictures, the same for the model and the text encoder", bool(ok))
    print("    window 4 prompt:", repr(texts[3]))

    _, _, log, seen = go(memory_frames=3)
    ok = [len(s) for s in seen] == [3, 4, 4, 5] and [e[0] for e in log] == [e[0] for e in blog]
    _, _, log, seen = go(memory_frames=1, clip_on=False, vae=FakeVAE())
    ok &= [len(s) for s in seen][1:] == [4] * (len(seen) - 1) and len(seen) > 1
    check("memory without a vae, or without the CLIP routed: the model still gets the stills, prompts unchanged", bool(ok))

    # hard_cuts: nothing carried, pictures filtered and renumbered per shot, memory numbered after them
    cut = DINNER.replace("[Shot 2] ", "")
    _, pieces, log, seen = go(prompt=cut, vae=FakeVAE(), memory_frames=2, voice_memory=True, hard_cuts=True)
    kinds = [[b["kind"] for b in s] for s in seen]
    ok = kinds == [["image"] * 3, ["image"] * 2, ["image"] * 2, ["image"] * 3 + ["audio"]]
    ok &= "<Picture 2> is an earlier moment" in log[1][0] and "<Picture 2> and <Picture 3> are earlier" in log[3][0]
    ok &= all(p_["mask"] is None or float(p_["mask"][0].min()) == 1 for p_ in pieces)
    ok &= all("Timeline:" in e[0] for e in log) and "] Close-up of the mother" in log[1][0]
    check("memory with hard_cuts (and auto_windows: one window per shot, each with its line): a new shot has nothing carried in but still gets the stills and the voice", bool(ok))

    # the user's own voice for the father wins, and counts first
    own = {"ref_audio_0": {"waveform": torch.rand(1, 2, 32000 * 3), "sample_rate": 32000}}
    _, _, log, seen = go(prompt=DINNER.replace("is the son.", "is the son. <Audio 1> is the voice of <Subject 1>."),
                         voice_memory=True, ref_audios=own, audio_vae=FakeAudioVAE())
    ok = all([b["kind"] for b in s] == ["image"] * 3 + ["audio"] for s in seen)
    twice = DINNER.replace("(S1) says, <d>[English] Enough", "(S1) says, <d>[English] Enough").replace(
        "<Subject 1> (S1) says, <d>[English] Enough", "<Subject 2> (S2) says, <d>[English] Enough")
    _, _, log, seen = go(prompt=twice.replace("is the son.", "is the son. <Audio 1> is the voice of <Subject 1>."),
                         voice_memory=True, ref_audios=own, audio_vae=FakeAudioVAE())
    ok &= len(seen[3]) == 5 and "<Audio 2> is the voice timbre reference for <Subject 2>" in log[3][0]
    check("memory voices: a voice the user connected is kept instead; others are numbered after it", bool(ok))


def test_extend_multi(model):
    W, H, N = 384, 256, 243
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    S, E, C = pack.POSITIONS
    a = torch.rand(39, H, W, 3)
    b = torch.rand(56, H, W, 3)
    cc = torch.rand(36, H, W, 3)                    # 36 -> 34 frames (17k): 10 latents
    aud = lambda sec: {"waveform": torch.rand(1, 2, int(32000 * sec)), "sample_rate": 32000}
    a_a, a_b = aud(39 / 24), aud(56 / 24)
    lat2, n, s0 = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), a, a_a, FakeAudioVAE(), S, 0, None,
        {"video_2": b, "video_3": cc}, {"audio_2": a_b}, position_2=E, position_3=C, frame_idx_3=85).result
    v, au = lat2["samples"].unbind()
    mv, ma = lat2["noise_mask"].unbind()
    T = v.shape[2]
    ok = n == 39 and s0 == 0
    spans = [(0, 39, a), (243 - 56, 56, b), (85, 34, cc)]
    for f0, nn, clip in spans:
        t0 = f0 // 17 * 5
        tk = pack_ext.clip_tokens(nn)
        want = pack_ext.encode_clip(FakeVAE(), clip[-nn:] if f0 == 0 else clip[:nn], nn)
        ok &= torch.equal(v[:, :, t0:t0 + tk], want[:, :, :tk]) and float(mv[:, :, t0:t0 + tk].max()) == 0
    ok &= float(mv.sum()) == mv[0, 0].numel() - (12 + 17 + 10) * mv.shape[-1] * mv.shape[-2]
    ok &= pack_ext.clip_tokens(34) == 10 and pack_ext.snap_frames(36) == 34 and pack_ext.snap_frames(36, True) == 22
    # the 17k encode: padded with 5 copies of the last frame, cut to its own 5k latents
    full = FakeVAE().encode(torch.cat([cc[:34], cc[33:34].expand(5, -1, -1, -1)], 0))
    ok &= torch.equal(pack_ext.encode_clip(FakeVAE(), cc[:34], 34), full[:, :, :10])
    # audio: clip 1 and video_2 frozen at their places, video_3 (no audio) generated
    a1 = hw.audio_ticks(39)
    b0, b1 = hw.audio_ticks(243 - 56), hw.audio_ticks(243)
    ok &= float(ma[..., :a1].max()) == 0 and float(ma[..., b0:b1].max()) == 0
    ok &= float(ma[..., hw.audio_ticks(85):hw.audio_ticks(119)].min()) == 1
    out = run(model, pos, lat2, comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2))[0]["samples"].unbind()
    for f0, nn, _ in spans:
        t0, tk = f0 // 17 * 5, pack_ext.clip_tokens(nn)
        ok &= torch.allclose(out[0][:, :, t0:t0 + tk].float(), v[:, :, t0:t0 + tk].float(), atol=1e-4)
    check("Extend Video, 3 clips: clip 1 at the start, video_2 at the end (with its audio), video_3 at frame 85 "
          "(36 frames -> 34, a 17k clip); all frozen through a sampler, the gaps generated", bool(ok))
    bad = 0
    for kw in (dict(position_2=C, frame_idx_2=17), dict(position_2=S)):
        try:
            pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), a, None, None, S, 0, None, {"video_2": b}, None, **kw)
        except ValueError as e:
            bad += "overlaps" in str(e)
    two_start = pack.MiniMaxH3ExtendVideo.execute(lat, FakeVAE(), None, None, None, S, 0, None,
                                                  {"video_2": b}, None, position_2=E).result
    check("Extend Video, several clips: overlapping clips are refused (custom or both at start); a video_2 alone works",
          bad == 2 and two_start[2] == 243 - 56)


def timeline(total, *clips):
    # "tracks" is the editor's own copy, here with a clip that a higher track covers: it must not be used
    clips = [dict(zip(("src", "in", "start", "len"), c)) for c in clips]
    return json.dumps({"version": 2, "total": total, "clips": clips,
                       "tracks": clips + [{"src": 1, "in": 0, "start": 0, "len": 17}]})


def test_timeline(model):
    W, H = 384, 256
    # the latent has another length (124) than the timeline (277): the node makes it the timeline's
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, 124).result[:2]
    v1, v2 = torch.rand(243, H, W, 3), torch.rand(100, H, W, 3)
    a1 = {"waveform": torch.rand(1, 2, 32000 * 11), "sample_rate": 32000}
    parts = [(1, 0, 0, 102), (1, 160, 153, 34), (2, 7, 221, 56)]
    node = pack.MiniMaxH3TimelineEditor
    out = node.execute(lat, FakeVAE(), FakeAudioVAE(), {"video_1": v1, "video_2": v2}, {"audio_1": a1},
                       timeline(277, *parts)).result[0]
    v, au = out["samples"].unbind()
    mv, ma = out["noise_mask"].unbind()
    want_v, want_a = h3._empty_av_latent(W, H, 277)[0]["samples"].unbind()
    ok = v.shape == want_v.shape and au.shape == want_a.shape and lat["samples"].unbind()[0].shape[2] == 37
    frozen = 0
    for src, first, start, n in parts:
        clip = (v1 if src == 1 else v2)[first:first + n]
        t0, tk = start // 17 * 5, pack_ext.clip_tokens(n)
        ok &= torch.equal(v[:, :, t0:t0 + tk], pack_ext.encode_clip(FakeVAE(), clip, n)[:, :, :tk])
        ok &= float(mv[:, :, t0:t0 + tk].max()) == 0
        b0, b1 = hw.audio_ticks(start), hw.audio_ticks(start + n)
        ok &= float(ma[..., b0:b1].max()) == 0 if src == 1 else float(ma[..., b0:b1].min()) == 1
        frozen += tk
    ok &= float(mv.sum()) == (mv.shape[2] - frozen) * mv.shape[-1] * mv.shape[-2]
    done = run(model, pos, out, comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2))[0]["samples"].unbind()
    keep = (mv[0, 0, :, 0, 0] == 0)
    ok &= torch.allclose(done[0][:, :, keep].float(), v[:, :, keep].float(), atol=1e-4)
    ok &= bool(done[0][:, :, ~keep].abs().amax(dim=(0, 1, 3, 4)).min() > 0)
    check("Video Regenerate/Extend: 3 parts of 2 videos frozen at their places with their sound, the gaps generated, and the "
          "length taken from the timeline", bool(ok))
    part = htl.audio_part({"waveform": torch.arange(32000 * 11).view(1, 1, -1), "sample_rate": 32000}, 48, 24)["waveform"]
    check("Video Regenerate/Extend: a part's sound starts at its own first frame", int(part[0, 0, 0]) == 64000 and part.shape[-1] == 64000)
    refused = 0
    for text, words in (("", "no timeline yet"), ("{", "cannot be read"), (timeline(243, (1, 0, 0, 243)), "nothing to generate"),
                        (timeline(276, (1, 0, 0, 102)), "17k+5"), (timeline(277, (1, 0, 5, 102)), "17-frame blocks"),
                        (timeline(277, (1, 0, 0, 100)), "17-frame blocks"), (timeline(277, (1, 0, 0, 102), (2, 0, 85, 34)), "overlaps"),
                        (timeline(277, (2, 60, 0, 51)), "only 100"), (timeline(277, (3, 0, 0, 51)), "not connected"),
                        (timeline(124, (1, 0, 85, 51)), "past the end")):
        try:
            node.execute(lat, FakeVAE(), None, {"video_1": v1, "video_2": v2}, None, text)
        except ValueError as e:
            refused += words in str(e)
    check("Video Regenerate/Extend: a timeline that cannot work is refused with the reason", refused == 10, "{}/10".format(refused))


def test_timeline_read():
    import av
    import folder_paths
    with tempfile.TemporaryDirectory() as d:
        old = folder_paths.get_temp_directory()
        folder_paths.set_temp_directory(d)
        try:
            ramp = torch.linspace(0, 1, 60).view(-1, 1, 1, 1).expand(60, 270, 481, 3)
            wave = torch.zeros(1, 1, 44100 * 3)
            wave[..., 44100:88200] = 0.5
            info = pack.MiniMaxH3TimelineRead.execute({"video_1": ramp, "video_2": ramp[:1]},
                                                      {"audio_1": {"waveform": wave, "sample_rate": 44100}}).ui["h3_timeline"]
            path = os.path.join(d, info[0]["subfolder"], info[0]["proxy"])
            with av.open(path) as f:
                shades = [float(x.to_ndarray(format="gray").mean()) for x in f.decode(video=0)]
            with av.open(path) as f:
                sound = sum(x.samples for x in f.decode(audio=0)) / 48000
        finally:
            folder_paths.set_temp_directory(old)
    p = info[0]["peaks"]
    check("Video Regenerate/Extend, reading: every frame in order in the small copy, its sound, and the waveform",
          len(shades) == 60 and shades == sorted(shades) and abs(sound - 2.5) < 0.1 and [i["frames"] for i in info] == [60, 1]
          and p[10] == 0 and p[30] == 0.5 and p[50] == 0 and info[1]["peaks"] is None, "{} {}".format(len(shades), sound))


def test_ref_hires(model):
    W0, H0, N = 1536, 864, 22
    vid = torch.rand(N, H0, W0, 3)
    ref = torch.rand(1, 512, 512, 3)
    args = dict(prompt="<Video 1> restyled.", length=N, ref_image_size="match", ref_images={"ref_image_0": ref},
                ref_videos={"ref_video_0": vid}, vae=FakeVAE())

    def blocks(cond):
        return [(b["kind"], b.get("latent_w"), b.get("latent_h"), tuple(b["latent"].shape)) for b in cond[0][1]["minimax_refs"]]
    nat = h3.MiniMaxH3ReferenceToVideo.execute(clip=FakeClip(), width=1536, height=864, **args).result
    same = pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=FakeClip(), width=1536, height=864, ref_video_size="native", **args).result
    big = pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=FakeClip(), width=1536, height=864, ref_video_size="match", **args).result
    ok = blocks(nat[0]) == blocks(same[0]) and torch.equal(nat[0][0][0], same[0][0][0])
    bn, bb = blocks(nat[0]), blocks(big[0])
    vi = [k for k, b in enumerate(bn) if b[0].startswith("video")][0]
    ok &= bn[vi][1:3] != bb[vi][1:3] and (bb[vi][1], bb[vi][2]) == (96, 54) and bb[vi][3][2] == bn[vi][3][2]
    ok &= [b for k, b in enumerate(bn) if k != vi] == [b for k, b in enumerate(bb) if k != vi]   # pictures untouched
    ok &= torch.equal(nat[0][0][0], big[0][0][0]) and torch.equal(nat[1]["samples"].unbind()[0], big[1]["samples"].unbind()[0])
    check("Reference to Video HiRes: native = the native node; match at 1536x864 gives the model the video at "
          "1536x864 ({}x{} native), same frames, same text encoding, pictures untouched".format(bn[vi][1] * 16, bn[vi][2] * 16), bool(ok))
    small = pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=FakeClip(), width=960, height=544, ref_video_size="match", **args).result
    nat_s = h3.MiniMaxH3ReferenceToVideo.execute(clip=FakeClip(), width=960, height=544, **args).result
    lowres = dict(args, ref_videos={"ref_video_0": torch.rand(N, 360, 640, 3)})
    up = pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=FakeClip(), width=1536, height=864, ref_video_size="match", **lowres).result
    nat_l = h3.MiniMaxH3ReferenceToVideo.execute(clip=FakeClip(), width=1536, height=864, **lowres).result
    check("Reference to Video HiRes match: below ~1 MP, and for a source smaller than the canvas, it equals native (never upscales)",
          blocks(small[0]) == blocks(nat_s[0]) and blocks(up[0]) == blocks(nat_l[0]))
    # it runs through the V2V node with windows and sync tiles
    m, c = patch2(model, FakeClip(), frames=39, tiles=True, tw=768, th=448, tov=128, tile_carry="sync")
    pos, lat = pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=c, width=1536, height=864, ref_video_size="match",
                                                            **dict(args, ref_videos={"ref_video_0": torch.rand(56, 864, 1536, 3)},
                                                                   length=56)).result
    ok = pos[0][1]["minimax_refs"][1]["latent_w"] == 96
    sigmas = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 2)
    out = run(m, pos, lat, sigmas)[0]["samples"].unbind()[0]
    check("Reference to Video HiRes refs (1536x864) run through the V2V node (windows + sync tiles)", ok and bool(torch.isfinite(out).all()))
    # one encode per video, at the large size (no second, native-size video encode)
    calls = []

    class CountVAE(FakeVAE):
        def encode(self, frames):
            calls.append(tuple(frames.shape[:3]))
            return FakeVAE.encode(self, frames)
    pack.MiniMaxH3ReferenceToVideoHiRes.execute(clip=FakeClip(), width=1536, height=864, ref_video_size="match",
                                                **dict(args, vae=CountVAE()))
    check("Reference to Video HiRes encodes each video once, directly at the larger size",
          sorted(calls) == sorted([(1, 512, 512), (N, 864, 1536)]))


def drifting_run(windows=4, step=0.12, scenes=None, jump=None, conds=None, mask=None, lat_v=None, **kw):
    """The window loop with a stand-in for the model: every window shows its scene (plus a little noise and a moving
    subject) in the look of the frames it is given, shifted a bit further. Returns (video, clean video, pieces)."""
    H, W = 24, 40
    kw = dict(dict(carry_mode="prefix", look_lock=True), **kw)
    prefix = kw["carry_mode"] == "prefix"
    T = 17 + (windows - 1) * 10                               # 56-frame windows that share 22 frames (7 latents)
    vshape, ashape = torch.Size((1, 24, T, H, W)), torch.Size((1, 32, 2, hw.audio_ticks(hw.frames_for_tokens(T))))
    g = torch.Generator().manual_seed(11)
    layouts = [torch.nn.functional.interpolate(torch.randn(1, 24, 6, 10, generator=g), size=(H, W), mode="bicubic")[:, :, None]
               for _ in range(2)]
    direction = torch.randn(24, generator=g)
    direction = (direction / direction.pow(2).mean().sqrt()).view(1, -1, 1, 1, 1)
    scenes = scenes or (lambda t0: 0)
    clean = torch.zeros(vshape)
    pieces = []

    class Guider:
        pass

    class Run:
        class_obj = Guider()

        def __call__(self, noise, latent, sampler, sigmas, mask, callback, disable, seed, latent_shapes=None):
            v, a = comfy.utils.unpack_latents(latent, latent_shapes)[:2]
            m = comfy.utils.unpack_latents(mask, latent_shapes)[0] if mask is not None else torch.ones_like(v)
            k = len(pieces)
            t0 = plan[k][0]
            true = layouts[scenes(t0)].expand(-1, -1, v.shape[2], -1, -1).clone()
            true += torch.randn(true.shape, generator=torch.Generator().manual_seed(k)) * 0.05
            true[:, :, :, 8:20, 4 + 2 * k:12 + 2 * k] = 1.0                           # the subject, moved a little
            held = 7 if prefix and t0 and t0 not in kw.get("cuts", ()) else 0
            before = (v[:, :, held - 1:held] - clean[:, :, t0 + held - 1:t0 + held]).mean(dim=(0, 2, 3, 4)).view(1, -1, 1, 1, 1) if held else (
                direction * step * k if t0 not in kw.get("cuts", ()) else 0)
            out = true + before + (direction * step if held else 0) + (direction * jump[1] if jump and k >= jump[0] and (k == jump[0] or not held) else 0)
            out = v * (1 - m) + out * m
            new = slice(held, None)
            clean[:, :, t0:t0 + v.shape[2]][:, :, new] = true[:, :, new]
            pieces.append({"in": v.clone(), "mask": m.clone(), "out": out.clone(), "t0": t0})
            return comfy.utils.pack_latents([out, a])[0]
    ex = Run()
    ex.class_obj.conds = {"positive": [conds or {}]}
    ex.class_obj.model_patcher = types.SimpleNamespace(load_device=torch.device("cpu"))
    wrap = hw.WindowsWrapper(56, 22, True, 0, 0, 0, False, carry_mode=kw["carry_mode"], look_lock=kw["look_lock"])
    plan = hw.plan_windows(T, 56, 22)
    if kw.get("cuts"):
        wrap.hard_cuts, wrap.schedule = True, []
        orig, hw.plan_shots = hw.plan_shots, lambda entries, t: [(c, 1) for c in kw["cuts"]]
        orig_w, hw.plan_shot_windows = hw.plan_shot_windows, lambda *a: (plan, set(kw["cuts"]))
        wrap.generation_state = lambda *a: None
        wrap.plan_memory = lambda *a: {}
    zeros = comfy.utils.pack_latents([lat_v if lat_v is not None else torch.zeros(vshape), torch.zeros(ashape)])[0]
    m_ = comfy.utils.pack_latents([mask.expand(vshape), torch.ones(ashape)])[0] if mask is not None else None
    try:
        out = wrap(ex, zeros, zeros, None, torch.tensor([1.0, 0.0]), m_, latent_shapes=[vshape, ashape])
    finally:
        if kw.get("cuts"):
            hw.plan_shots, hw.plan_shot_windows = orig, orig_w
    return comfy.utils.unpack_latents(out, [vshape, ashape])[0], clean, pieces


def test_look_lock():
    def off_by(out, clean, a, b=None):
        return float((out - clean)[:, :, a:b].mean(dim=(0, 2, 3, 4)).pow(2).mean().sqrt())

    out0, clean, _ = drifting_run(windows=6, look_lock=False)
    out, clean1, pieces = drifting_run(windows=6)
    a, b = off_by(out0, clean, -10), off_by(out, clean1, -6)
    check("look lock: drift that builds up over 6 windows ({:.2f}) is pulled back ({:.2f})".format(a, b), a > 0.5 and b < 0.05)
    # one window only: the first is the reference and is never touched
    check("look lock: the first window is unchanged", torch.allclose(out[:, :, :17], pieces[0]["out"], atol=1e-5))
    ok = True
    for p in pieces[1:]:
        ok &= bool((p["mask"][:, :, :7] == 0).all()) and torch.allclose(p["in"][:, :, :7], out[:, :, p["t0"]:p["t0"] + 7], atol=1e-5)
    check("look lock (prefix): the next window carries the corrected frames, and they stay exactly as they are", ok)
    d = (out - clean1)[:, :, 17:27].mean(dim=(0, 3, 4)).pow(2).mean(0).sqrt()
    check("look lock (prefix): the correction comes in over the first new frames, without a jump",
          bool((d[:5].diff() < 0.01).all()) and float(d[0]) > float(d[4]))
    out0, clean, _ = drifting_run(windows=4, carry_mode="guide", look_lock=False)
    out, clean1, _ = drifting_run(windows=4, carry_mode="guide", step=0.06)
    b = off_by(out, clean1, -6)
    check("look lock (carry_frames): drift is pulled back too ({:.2f} -> {:.2f})".format(off_by(out0, clean, -6), b), b < 0.05)

    # left alone: another framing, a sudden change of light, a guide picture or frozen clip of the user's
    same = lambda **k: torch.equal(drifting_run(windows=2, **k)[0], drifting_run(windows=2, look_lock=False, **k)[0])
    check("look lock leaves a differently framed window alone", same(scenes=lambda t0: int(t0 > 0)))
    check("look lock leaves a sudden change of light alone", same(jump=(1, 0.4)))
    guide = {"minimax_keyframes": [{"resolved_frame_index": 85, "latent": torch.zeros(1, 24, 1, 24, 40)}]}
    check("look lock leaves a window with a guide picture alone", same(conds=guide))
    start = {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 24, 40)}]}
    check("look lock: a guide in the first window does not stop the second", not same(conds=start))
    mask = torch.ones(1, 1, 27, 24, 40)
    mask[:, :, 20:] = 0
    check("look lock leaves a window with a frozen clip alone", same(mask=mask, lat_v=torch.full((1, 24, 27, 24, 40), 0.3)))

    # a cut: the new shot is not pulled to the old one, and the window after it is held to the new shot
    kw = dict(windows=4, cuts=(20,), scenes=lambda t0: int(t0 >= 20))
    out0, _, _ = drifting_run(look_lock=False, **kw)
    out, clean, pieces = drifting_run(**kw)
    ok = torch.allclose(out[:, :, 20:37], pieces[2]["out"], atol=1e-5) and off_by(out, clean, -6) < off_by(out0, clean, -6) / 3
    check("look lock with hard cuts: each shot is held to its own first window", ok)

    # short windows and small pictures
    ref = hl.reference(torch.randn(1, 24, 7, 8, 8), 0)
    win = torch.randn(1, 24, 4, 8, 8)
    ok = torch.isfinite(hl.lock(win, 5, 2, ref, True)[0]).all() and torch.equal(hl.lock(win, 5, 4, ref, True)[0], win)
    check("look lock: very short windows and small pictures work", bool(ok))


def test_look_lock_sampling(model):
    W, H, N = 384, 256, 175
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 2)
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    limits, hl.ALIKE, hl.SHIFT = (hl.ALIKE, hl.SHIFT), (-2.0, -1.5), (50.0, 60.0)     # the tiny model draws noise
    try:
        out, pieces = sample_pieces(longgen(model, look_lock=True), pos, lat, sigmas)
    finally:
        hl.ALIKE, hl.SHIFT = limits
    windows = hw.plan_windows(lat["samples"].unbind()[0].shape[2], 56, 22)
    ok, changed = len(pieces) == len(windows), 0
    for k in range(1, len(windows)):
        t0 = windows[k][0]
        ck = windows[k - 1][0] + windows[k - 1][1] - t0
        ok &= torch.allclose(pieces[k]["lat"][0][:, :, :ck].float(), out[0][:, :, t0:t0 + ck].float(), atol=1e-4)
        changed += not torch.allclose(pieces[k]["out"][0][:, :, ck:].float(), out[0][:, :, t0 + ck:t0 + windows[k][1]].float(), atol=1e-4)
    check("look lock through the node: every later window is corrected before the next one carries on from it",
          bool(ok) and changed == len(windows) - 1)


def test_extend_no_vae(model):
    W, H, N = 256, 128, 175
    pos, lat = h3.MiniMaxH3ImageToVideo.execute(FakeClip(), FakeVAE(), "p", W, H, N).result[:2]
    v, a = lat["samples"].unbind()
    clip_lat = {"samples": comfy.nested_tensor.NestedTensor((torch.randn_like(v[:, :, :22]), torch.randn_like(a[..., :hw.audio_ticks(73)])))}
    frames = torch.rand(22, H, W, 3)
    node, (S, E, C) = pack.MiniMaxH3ExtendVideo, pack.POSITIONS
    one = node.execute(lat, FakeVAE(), position=S, clip_latent=clip_lat).result
    two = node.execute(latent=lat, position=S, clip_latent=clip_lat).result
    ok = one[1:] == two[1:] and all(torch.equal(x, y) for k in ("samples", "noise_mask")
                                    for x, y in zip(one[0][k].unbind(), two[0][k].unbind()))
    # a video next to clip_latent is not used, so it needs no vae either
    three = node.execute(latent=lat, position=S, clip_latent=clip_lat, video=frames).result
    ok &= torch.equal(three[0]["samples"].unbind()[0], one[0]["samples"].unbind()[0])
    refused = 0
    for kw in (dict(video=frames), dict(clip_latent=clip_lat, videos={"video_2": frames}, position_2=E)):
        try:
            node.execute(latent=lat, position=S, **kw)
        except ValueError as e:
            refused += "connect vae" in str(e)
    info = node.INPUT_TYPES()
    ok &= "vae" not in info["required"] and list(info["optional"])[0] == "vae"
    check("Extend Video without vae: clip_latent gives the same latent as with it; a video is refused with the reason",
          bool(ok) and refused == 2)


def masked(lat, *gaps, sound=None):
    """A latent with random content where only the gaps (first latent, end) are made; sound: other gaps for it."""
    v, a = lat["samples"].unbind()
    g = torch.Generator().manual_seed(7)
    v, a = torch.randn(v.shape, generator=g), torch.randn(a.shape, generator=g)
    mv, ma = torch.zeros_like(v[:, :1]), torch.zeros_like(a[:, :1])
    for t0, t1 in gaps:
        mv[:, :, t0:t1] = 1
    for t0, t1 in gaps if sound is None else sound:
        ma[..., hw.audio_ticks(hw.frames_for_tokens(t0)):hw.audio_ticks(hw.frames_for_tokens(t1))] = 1
    if gaps and gaps[-1][1] == v.shape[2] and sound is None:
        ma[..., hw.audio_ticks(hw.frames_for_tokens(gaps[-1][0])):] = 1
    return {"samples": comfy.nested_tensor.NestedTensor((v, a)), "noise_mask": comfy.nested_tensor.NestedTensor((mv, ma))}


def test_skip_kept(model):
    """Windows that hold only kept frames are not sampled, and the rest comes out as when they were."""
    W, H, N = 256, 128, 243                  # 72 latents
    full = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 3)
    lines = "A room.\nTimeline:\n[0s-3s] He sits.\n[3s-6s] He stands up.\n[6s-10.1s] He leaves."
    plate, ref = torch.rand(N, H, W, 3), torch.rand(1, H, W, 3)
    end, start, middle = [(50, 72)], [(0, 12)], [(30, 42)]
    prefix = dict(window_mode="Manual", window_frames=56, carry_prefix_frames=22)
    tiles = dict(frames=56, tiles=True, tw=160, th=128, tov=64)

    def go(make, gaps, skip, sigmas=full, sound=None, options=None):
        log = []
        m, c = make(GenClip(log))
        wrapper_of(m).skip_kept = skip and wrapper_of(m).skip_kept
        if options:
            m.model_options.update(options)
        if wrapper_of(m).schedule is None:
            pos, lat = conditioning(c, plate, ref, W, H, N, guide=False)
        else:
            pos, lat = h3.MiniMaxH3ImageToVideo.execute(c, FakeVAE(), lines, W, H, N).result[:2]
        lat = masked(lat, *gaps, sound=sound) if gaps is not None else lat
        n0 = len(log)
        out, pieces = sample_pieces(m, pos, lat, sigmas)
        return [x.float().cpu() for x in out], len(pieces), len(log) - n0, lat

    long2 = lambda **kw: lambda c: longgen_v2(model, c, vae=FakeVAE(), **kw)
    old = lambda **kw: lambda c: pack.MiniMaxH3LongGeneration.execute(model, **dict(dict(
        prompt_schedule="", continuous_shot=True, window_frames=56, short_final_window=False, min_final_window_frames=22,
        carry_mode="prefix", carry_prefix_frames=22, overlap_frames=39, clip=c), **kw)).result
    v2v = lambda **kw: lambda c: patch2(model, c, **kw)
    cases = [("Auto, ending made", long2(max_window_frames=90), end), ("Manual, ending made", long2(**prefix), end),
             ("opening made", long2(**prefix), start), ("gap in the middle", long2(**prefix), middle),
             ("two gaps", long2(**prefix), [(0, 7), (55, 72)]),
             ("carry_frames", long2(**dict(prefix, carry_mode="carry_frames", carry_prefix_frames=5, overlap_frames=22)), end),
             ("skip_tail", long2(**dict(prefix, skip_tail=True)), end), ("look_lock", long2(**dict(prefix, look_lock=True)), end),
             ("keystone", long2(**dict(prefix, keystone=True)), end),
             ("keystone strong", long2(**dict(prefix, keystone=True, keystone_strength="strong")), end),
             ("memory_frames", long2(max_window_frames=90, memory_frames=2, voice_memory=True), end),
             ("Long Generation OLD", old(), end), ("V2V", v2v(frames=56), end),
             ("V2V sync tiles", v2v(**tiles), middle), ("V2V own_tile", v2v(**dict(tiles, tile_carry="own_tile")), end),
             ("V2V blended", v2v(**dict(tiles, tile_carry="blended", color_match=True)), end)]
    bad = []
    for name, make, gaps in cases:
        (v0, a0), n0, e0, lat = go(make, gaps, False)
        (v1, a1), n1, e1, _ = go(make, gaps, True)
        v, a = lat["samples"].unbind()
        mv, ma = (x.expand(y.shape) == 0 for x, y in zip(lat["noise_mask"].unbind(), (v, a)))
        same = torch.allclose(v0, v1, atol=1e-3) and torch.allclose(a0, a1, atol=1e-3)
        kept = torch.allclose(v1[mv], v[mv], atol=1e-5) and torch.allclose(a1[ma], a[ma], atol=1e-5)
        if not (n1 < n0 and e1 <= e0 and same and kept):
            bad.append("{}: pieces {} -> {}, prompts {} -> {}, same {}, kept {}".format(name, n0, n1, e0, e1, same, kept))
    check("windows with only kept frames are skipped: no sampling, no prompt, same result, in Long Generation (new and OLD) "
          "and V2V ({} setups)".format(len(cases)), not bad, "; ".join(bad))
    bad = []
    m_diff = {"denoise_mask_function": lambda sigma, mask, extra_options=None: mask}
    for name, make, gaps, kw in (("no mask", long2(**prefix), None, {}), ("kept picture, new sound", long2(**prefix), end, {"sound": [(0, 72)]}),
                                 ("sigmas that stop above 0", long2(**prefix), end, {"sigmas": full[:-1]}),
                                 ("Differential Diffusion", long2(**prefix), end, {"options": m_diff}),
                                 ("V2V OLD", lambda c: patch(model, c, frames=56), end, {})):
        (v0, a0), n0, _, _ = go(make, gaps, False, **kw)
        (v1, a1), n1, _, _ = go(make, gaps, True, **kw)
        if n0 != n1 or not torch.equal(v0, v1) or not torch.equal(a0, a1):
            bad.append("{}: pieces {} -> {}".format(name, n0, n1))
    check("windows are not skipped without a mask, when the sound is new, with split sigmas, with Differential Diffusion and "
          "in V2V OLD", not bad, "; ".join(bad))
    (v1, a1), n, _, lat = go(long2(**prefix), [], True)
    v, a = lat["samples"].unbind()
    check("everything kept: nothing is sampled and the latent comes back", n == 0 and torch.allclose(v1, v, atol=1e-5)
          and torch.allclose(a1, a, atol=1e-5))


if __name__ == "__main__":


    test_plans()
    test_short_final_window_plan()
    test_guide_helpers()
    test_exact_crop()
    test_tile_count()
    test_schedule_parsing()
    test_memory_planning()
    test_memory_timing()
    test_silent_lines()
    test_no_lost_lines()
    test_split_line()
    test_late_join()
    test_auto_times()
    test_place_lines()
    test_look_lock()
    test_timeline_read()
    with tempfile.TemporaryDirectory() as d:
        model = tiny_model(os.path.join(d, "tiny_h3.safetensors"))
        test_one_window_is_native(model)
        test_switch_off_is_native(model)
        test_short_final_window_sampling(model)
        test_windows(model)
        test_ksampler(model)
        test_stage2_tiles(model)
        test_tile_audio(model)
        test_tile_count_sampling(model)
        test_tile_carry(model)
        test_carry_frames(model)
        test_tile_sync(model)
        test_multi_guide(model)
        test_prefix(model)
        test_long_generation_prefix(model)
        test_until(model)
        test_ref_hires(model)
        test_full_res_plate(model)
        test_long_generation(model)
        test_extend(model)
        test_extend_position(model)
        test_skip_tail(model)
        test_keystone(model)
        test_keystone_strong(model)
        test_audio_fade(model)
        test_extend_latent(model)
        test_extend_no_vae(model)
        test_hard_cuts(model)
        test_hard_cuts_refs(model)
        test_hard_cuts_first_last(model)
        test_auto_windows(model)
        test_long_generation_v2(model)
        test_auto_times_sampling(model)
        test_memory(model)
        test_extend_multi(model)
        test_look_lock_sampling(model)
        test_kept_footage(model)
        test_skip_kept(model)
        test_timeline(model)
    print("\n{} failure(s)".format(len(FAILS)))
    sys.exit(1 if FAILS else 0)
