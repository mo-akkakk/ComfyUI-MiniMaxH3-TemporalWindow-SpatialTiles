from comfy_api.latest import ComfyExtension, io

import logging

from .h3_extend import MAX_EXTRA_CLIPS, POSITIONS, freeze_clips
from .h3_guides import apply_until, keyframe_counts, tag_new_keyframes
from .h3_refs import BigVideoVAE, set_video_block_sizes
from .h3_timeline import MAX_VIDEOS, build, read_videos
from .h3_windows import WindowsWrapper, apply, audio_ticks, parse_schedule, recording_clip


class MiniMaxH3TemporalWindow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TemporalWindow",
            display_name="Minimax H3 V2V Temporal Window & Spatial Tiles OLD (mo-akkakk)",
            category="model/patch/minimax",
            search_aliases=["h3 temporal window", "h3 spatial tiles", "h3 long video", "minimax overlap", "context windows", "mo-akkakk"],
            description="The 1.4.0 layout of the V2V node, kept so saved workflows keep their settings. For new workflows use "
                        "'Minimax H3 V2V Temporal Window & Spatial Tiles' (prefix carry, tidier settings). "
                        "Put after the model, and route the CLIP through it into Reference to Video. "
                        "Samples the video as overlapping temporal windows, one after another: each window is a normal H3 run on its "
                        "slice of the plate, starts from the previous window's finished overlap frames (frame-0 guide), and the "
                        "overlap is crossfaded. Optional spatial tiles, each following its crop of the plate. Works with KSampler and SamplerCustomAdvanced.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip", optional=True,
                              tooltip="Route the CLIP through here into Reference to Video so each window re-encodes the prompt with only "
                                      "its own slice of <Video N> (timestamps from 0), like a manual batch. Strongly recommended."),
                io.Image.Input("plate", optional=True,
                               tooltip="Optional, for tiles: the full-resolution version of the video you feed as ref_video_0 "
                                       "(same frames, same order, at least as long). Each tile's plate piece is then cut from it "
                                       "exactly and at full detail, instead of from Reference to Video's 768p copy. Needs vae. "
                                       "Feed it at about your output resolution (a 4K plate works but uses a lot of RAM). See plate_scale."),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE, used with plate to encode each tile's plate piece."),
                io.Boolean.Input("temporal_windows", default=True,
                                 tooltip="Split the shot into overlapping temporal windows. Off = the whole length runs as one native H3 pass."),
                io.Int.Input("window_frames", default=124, min=22, max=3600, step=17,
                             tooltip="Frames per window (17k+5). Keep it inside what works natively for you, e.g. <= 192."),
                io.Int.Input("overlap_frames", default=22, min=5, max=1000, step=17,
                             tooltip="Frames shared by neighbouring windows (5, 22, 39...). The next window regenerates them and they are crossfaded; carry_frames of them guide the next window."),
                io.Boolean.Input("short_final_window", default=False,
                                 tooltip="Let the last window be shorter than window_frames instead of pulling it back to full length. "
                                         "Saves the frames that would be generated twice at the end, which matters most with large windows. Off = previous behaviour."),
                io.Int.Input("min_final_window_frames", default=22, min=5, max=3600, step=17,
                             tooltip="With short_final_window on: the last window is never shorter than this (17k+5: 5, 22, 39, 56...). "
                                     "If the natural tail is shorter, the window is pulled back only far enough to reach it."),
                io.Boolean.Input("carry_overlap", default=True,
                                 tooltip="Give each window the previous window's finished overlap frames (video and audio) as a guide (see carry_frames)."),
                io.Int.Input("carry_frames", default=22, min=5, max=1000, step=17,
                             tooltip="With carry_overlap: how many frames of the overlap the next window gets as its guide (5, 22, 39...), "
                                     "taken right before its new frames. Equal to or above overlap_frames = the whole overlap (as before 1.2.0). "
                                     "Fewer = less extra memory from window 2 on, while the whole overlap is still crossfaded. "
                                     "Capped at overlap_frames."),
                io.Boolean.Input("spatial_tiles", default=False,
                                 tooltip="Split each window into overlapping tiles, for stage 1 or stage 2. Each tile follows its crop of the plate. Without a reference video, a full-denoise pass in tiles repeats the subject."),
                io.Combo.Input("tile_mode", options=["tile_size", "tile_count"], default="tile_size",
                               tooltip="How tiles are set. tile_size: use tile_width / tile_height (pixels). tile_count: split the frame "
                                       "into tiles_across x tiles_down tiles; their size follows from the frame size. Both use tile_overlap."),
                io.Int.Input("tile_width", default=960, min=256, max=16384, step=32,
                             tooltip="Tile width in pixels (tile_mode = tile_size)."),
                io.Int.Input("tile_height", default=544, min=256, max=16384, step=32,
                             tooltip="Tile height in pixels (tile_mode = tile_size)."),
                io.Int.Input("tiles_across", default=2, min=1, max=16,
                             tooltip="With tile_mode = tile_count: number of tiles horizontally (1 = no horizontal split)."),
                io.Int.Input("tiles_down", default=2, min=1, max=16,
                             tooltip="With tile_mode = tile_count: number of tiles vertically (1 = no vertical split)."),
                io.Int.Input("tile_overlap", default=256, min=0, max=8192, step=32,
                             tooltip="Pixels shared by neighbouring tiles, used in both tile modes."),
                io.Combo.Input("tile_carry", options=["sync", "own_tile", "blended"], default="sync",
                               tooltip="How tiles are sampled and continued. sync (recommended) = all tiles take every sampling step "
                                       "together and their overlaps are averaged after each step, so neighbouring tiles agree on where "
                                       "things are: no ghosting where a moving subject crosses a seam. Each window then continues from "
                                       "the agreed picture. Works with or without temporal windows; same VRAM, about the same time; "
                                       "the tile color_match is not needed and is skipped. "
                                       "own_tile = each tile is sampled on its own, blended at the end, and continues from its own "
                                       "frames of the previous window (1.2.0 default). blended = like own_tile but continues from the "
                                       "blended picture (1.0.6 and earlier)."),
                io.Combo.Input("tile_audio", options=["generate_once", "keep_input"], default="generate_once",
                               tooltip="With tiles: generate_once = use the soundtrack generated by the first tile (instead of averaging one per tile). "
                                       "keep_input = output the incoming audio latent untouched (stage 2, when stage 1's audio is final)."),
                io.Boolean.Input("crop_ref_images_per_tile", default=True,
                                 tooltip="With tiles, crop <Picture N> to each tile too. On when the picture is a frame of this shot; off for character/style references."),
                io.Boolean.Input("color_match", default=False,
                                 tooltip="Remove a small colour/brightness offset (per-channel median, clamped) between a tile and the "
                                         "tiles already blended into its overlap, and between a window and the previous one over their overlap. Off = no correction."),
                io.Float.Input("plate_scale", default=1.0, min=0.25, max=1.0, step=0.05,
                               tooltip="Only with the plate input connected. Size of each tile's plate piece relative to the tile. "
                                       "1.0 = full detail (slowest: about 4x the reference tokens of no plate). 0.5 = a quarter of the "
                                       "reference tokens, much faster, still exactly aligned and sharper than without a plate."),
            ],
            outputs=[io.Model.Output(), io.Clip.Output()],
        )

    @classmethod
    def execute(cls, model, temporal_windows, window_frames, overlap_frames, short_final_window, min_final_window_frames,
                carry_overlap, carry_frames, spatial_tiles, tile_mode, tile_width, tile_height, tiles_across,
                tiles_down, tile_overlap, tile_carry, tile_audio, crop_ref_images_per_tile, color_match, plate_scale,
                clip=None, plate=None, vae=None) -> io.NodeOutput:
        wrapper = WindowsWrapper(window_frames if temporal_windows else 0, overlap_frames, carry_overlap,
                                 tile_height // 16 if spatial_tiles else 0, tile_width // 16 if spatial_tiles else 0,
                                 tile_overlap // 16, crop_ref_images_per_tile,
                                 min_final_window_frames if short_final_window else 0,
                                 tile_audio, color_match, tile_carry, plate if spatial_tiles else None, vae, plate_scale,
                                 tile_counts=(tiles_across, tiles_down) if spatial_tiles and tile_mode == "tile_count" else None,
                                 carry_frames=carry_frames if carry_frames < overlap_frames else 0)
        return io.NodeOutput(apply(model, wrapper), recording_clip(clip) if clip is not None else None)


def long_generation(model, clip, prompt_schedule, continuous_shot, window_frames, min_final_window_frames, carry_mode,
                    carry_prefix_frames, overlap_frames, first_last_images, skip_tail, keystone, keystone_step,
                    audio_fade_frames, hard_cuts, auto_windows, memory_frames, voice_memory, vae, look_lock,
                    keystone_strength, late_join=False, window_setting="window_frames",
                    auto_time=False):
    """Both Long Generation nodes. window_setting: what the node calls window_frames."""
    if carry_mode == "prefix":
        if carry_prefix_frames >= window_frames:
            raise ValueError("Minimax H3 Long Generation: carry_prefix_frames ({}) must be less than {} ({}), "
                             "so each window has new frames to make.".format(carry_prefix_frames, window_setting, window_frames))
        overlap, carry, mode = carry_prefix_frames, 0, "prefix"
    else:
        overlap, mode = overlap_frames, "guide"
        carry = carry_prefix_frames if carry_prefix_frames < overlap_frames else 0
    wrapper = WindowsWrapper(window_frames, overlap, True, 0, 0, 0, False, min_final_window_frames,
                             schedule=parse_schedule(prompt_schedule), image_policy=first_last_images,
                             continuous=continuous_shot, carry_frames=carry, carry_mode=mode, skip_tail=skip_tail,
                             keystone=keystone, keystone_step=keystone_step,
                             audio_fade_ticks=audio_ticks(audio_fade_frames) if audio_fade_frames > 0 else 0,
                             hard_cuts=hard_cuts, auto_windows=auto_windows, memory_frames=memory_frames,
                             voice_memory=voice_memory, memory_vae=vae, look_lock=look_lock,
                             keystone_strength=keystone_strength, late_join=late_join, window_setting=window_setting,
                             auto_time=prompt_schedule if auto_time else None, skip_kept=True)
    return io.NodeOutput(apply(model, wrapper), recording_clip(clip, record_all=True) if clip is not None else None)


class MiniMaxH3LongGeneration(io.ComfyNode):
    """The Long Generation node up to 1.15.2, kept as it was for saved workflows. The current one is
    MiniMaxH3LongGenerationV2."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LongGeneration",
            display_name="Minimax H3 Long Generation OLD (mo-akkakk)",
            category="model/patch/minimax",
            search_aliases=["h3 long generation", "h3 prompt schedule", "h3 long t2v", "h3 long i2v", "minimax long video", "mo-akkakk"],
            description="For text-to-video, image-to-video and first/last-frame generation (no reference video). Put after the model, "
                        "and route the CLIP through it into Image to Video or Reference to Video. The video is generated as overlapping "
                        "windows, one after another, each continuing from the previous one, with an optional prompt schedule so the "
                        "story moves on instead of restarting every window. For video-to-video use the V2V node instead.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip", optional=True,
                              tooltip="Route the CLIP through here into Image to Video or Reference to Video. Needed for the prompt schedule "
                                      "and for keeping the first/last image only in its own window."),
                io.String.Input("prompt_schedule", multiline=True, default="",
                                tooltip="Optional timeline for the whole video, one line per action, in seconds (H3 runs at 24 fps):\n"
                                        "0s: he walks along the street\n6s: he stops at the bakery window\n"
                                        "or H3's own format: [0s-6s] he walks along the street\n"
                                        "Write the look, character and setting once in the conditioning node's prompt; it is kept for "
                                        "every window. Each window then gets that scene plus the part of this timeline it covers, "
                                        "re-timed so the window starts at 0 s. Empty = a 'Timeline:' written in the conditioning "
                                        "prompt is re-timed the same way; with none, every window uses the prompt as it is."),
                io.Boolean.Input("continuous_shot", default=True,
                                 tooltip="Add 'One continuous shot, no cuts.' to every window's prompt, so H3 continues the carried "
                                         "frames instead of cutting to a new shot when the action changes. Turn off if you want cuts."),
                io.Int.Input("window_frames", default=124, min=22, max=3600, step=17,
                             tooltip="Frames per window (17k+5). 124 = 5.2 s. Keep it inside what works natively for you."),
                io.Boolean.Input("short_final_window", default=False,
                                 tooltip="Let the last window be shorter than window_frames instead of pulling it back to full length."),
                io.Int.Input("min_final_window_frames", default=22, min=5, max=3600, step=17,
                             tooltip="With short_final_window on: the last window is never shorter than this (17k+5: 5, 22, 39, 56...)."),
                io.Combo.Input("carry_mode", options=["prefix", "carry_frames"], default="prefix",
                               tooltip="How each window continues from the previous one. "
                                       "prefix (default): the previous window's last carry_prefix_frames are put into the start "
                                       "of the next window as frozen frames. They are not generated again, so the hand-off is "
                                       "exact (no crossfade) and they add no extra tokens. "
                                       "carry_frames: the 1.5.0 method. Windows overlap by overlap_frames, the next window "
                                       "regenerates the overlap guided by the previous window's last carry_prefix_frames "
                                       "(extra tokens), and the two versions are crossfaded."),
                io.Int.Input("carry_prefix_frames", default=39, min=5, max=1000, step=17,
                             tooltip="prefix: how many frames of the previous window start the next one, frozen (5, 22, 39...). "
                                     "Without a reference video these frames are what the next window continues the motion "
                                     "from, so 39 is recommended. Must be less than window_frames. "
                                     "carry_frames: how many of the overlap frames guide the next window (at or above "
                                     "overlap_frames = the whole overlap)."),
                io.Int.Input("overlap_frames", default=39, min=5, max=1000, step=17,
                             tooltip="carry_mode = carry_frames only: frames shared by neighbouring windows (5, 22, 39...). "
                                     "Without a reference video the overlap is what carries the motion forward, so use more than "
                                     "for V2V (39 recommended)."),
                io.Combo.Input("first_last_images", options=["own_window", "all_windows"], default="own_window",
                               tooltip="Image to Video's first/last frame images in the prompt. own_window: the first image is only in the "
                                       "first window's prompt and the last image only in the last window's (matches where they are "
                                       "used as frames). all_windows: every window's prompt shows them (can help keep a character's "
                                       "look, but later windows may drift back toward the first frame)."),
                io.Boolean.Input("skip_tail", default=False,
                                 tooltip="Drop the last 17 frames of each window (not the last one) before the next window carries on from it. H3's "
                                         "final frames are slightly softer and its motion winds down there; with this on, the next window "
                                         "starts 17 frames earlier, carries the good frames before them and makes those 17 again in "
                                         "its strong middle. Costs about 10% more time on long videos (more windows). No effect with one window."),
                io.Boolean.Input("keystone", default=False,
                                 tooltip="carry_mode = prefix: every later window is shown window 1's first frame (made before any "
                                         "drift) in place of its own first frame, from keystone_step on. The window's real frames are "
                                         "unchanged; the keystone pulls its colour, light and sharpness back to window 1, against the "
                                         "slow drift of long videos."),
                io.Int.Input("keystone_step", default=1, min=0, max=100,
                             tooltip="keystone: the sampling step (0 = first) from which the keystone is shown. The steps before it "
                                     "let each window set its own pose first. 1 for 4-8 step LoRAs; about a quarter of the steps "
                                     "otherwise."),
                io.Int.Input("audio_fade_frames", default=0, min=0, max=48,
                             tooltip="carry_mode = prefix: the last frames of the held (carried) audio are partly regenerated, more "
                                     "toward the join, so the sound hands over smoothly instead of switching at one point. 0 = off; "
                                     "7 (about 0.3 s) to try if you hear a pop or jump at window joins."),
                io.Boolean.Input("hard_cuts", default=False,
                                 tooltip="For a video of several shots. A timeline line that starts with \"cut:\", \"[Shot N]\" or "
                                         "\"hard cut\" starts a new shot: a new window starts there (snapped to the nearest 17-frame "
                                         "block) and nothing is carried across the cut, so the new shot starts fresh. Within a shot, "
                                         "windows carry on as usual. Each window is told only its own shot's lines, and each "
                                         "shot gets only the reference pictures its lines name (plus those named only in the "
                                         "scene text, e.g. the room)."),
                io.Boolean.Input("auto_windows", default=False,
                                 tooltip="Windows follow the timeline: each line gets a window of its own, as long as that "
                                         "line (plus the frames carried in), so a short action gets a short window and every "
                                         "action or sentence is made whole inside one window. window_frames becomes the "
                                         "longest window: a longer line is split into windows of that length plus a shorter "
                                         "one for the rest. Windows still carry on from each other as usual. A line under "
                                         "about 17 frames joins the next one."),
                io.Int.Input("memory_frames", default=0, min=0, max=8,
                             tooltip="How many stills from earlier in the video each later window is given as reference "
                                     "pictures, so it remembers people, clothes and places it can no longer see. 0 = off; "
                                     "1-3 to try. The opening frame comes first, then the first clean frame of the newest "
                                     "earlier lines. A still of other people only (its line names pictures, but none of "
                                     "this window's) is left out. Connect the video VAE to vae so the text encoder sees "
                                     "the stills too. Made for Reference to Video (the ref2va model)."),
                io.Boolean.Input("voice_memory", default=False,
                                 tooltip="Someone who speaks again in a later window is given their own earlier voice as "
                                         "reference audio. Needs lines written as <Subject 1> (S1) says, <d>...</d>; the voice "
                                         "comes from the first line of at least 2 s that the person speaks alone. No audio VAE "
                                         "needed. Made for Reference to Video (the ref2va model)."),
                io.Vae.Input("vae", optional=True,
                             tooltip="Video VAE, only for memory_frames: turns the stills into pictures for the text encoder. "
                                     "The text encoder and the model are then loaded again for each window that gets stills."),
                io.Boolean.Input("look_lock", default=False,
                                 tooltip="Against the slow drift of colour and brightness over many windows: each finished "
                                         "window is compared with the first one and its shift in colour and light is taken "
                                         "off before the next window carries on from it. Best for one long shot with about "
                                         "the same framing. With hard_cuts each shot is held to its own first window. A "
                                         "window that is framed differently, or whose light changes a lot at once, is left "
                                         "alone. Turn it off for a slow change of light you want, such as a sunset."),
                io.Combo.Input("keystone_strength", options=["normal", "strong"], default="normal",
                               tooltip="Only with keystone on. normal: every later window is shown window 1's first frame in "
                                       "place of its own first frame. strong: it is shown the opening of window 1 in place "
                                       "of all its carried frames except the last 8, which keep the motion going. Holds "
                                       "the look and sharpness more firmly, but the movement, pose or lips can jump at a "
                                       "window join. Best with carry_prefix_frames 22 or more."),
            ],
            outputs=[io.Model.Output(), io.Clip.Output()],
        )

    @classmethod
    def execute(cls, model, prompt_schedule, continuous_shot, window_frames, short_final_window, min_final_window_frames,
                carry_mode, carry_prefix_frames, overlap_frames, first_last_images="own_window", skip_tail=False,
                keystone=False, keystone_step=1, audio_fade_frames=0, hard_cuts=False, auto_windows=False,
                memory_frames=0, voice_memory=False, clip=None, vae=None, look_lock=False,
                keystone_strength="normal") -> io.NodeOutput:
        return long_generation(model, clip, prompt_schedule, continuous_shot, window_frames,
                               min_final_window_frames if short_final_window else 0, carry_mode, carry_prefix_frames,
                               overlap_frames, first_last_images, skip_tail, keystone, keystone_step, audio_fade_frames,
                               hard_cuts, auto_windows, memory_frames, voice_memory, vae, look_lock, keystone_strength)


class MiniMaxH3LongGenerationV2(io.ComfyNode):
    """Long Generation with window_mode in place of auto_windows. Settings that both nodes have are taken from the OLD
    node; only the window settings are new."""

    @classmethod
    def define_schema(cls):
        schema = MiniMaxH3LongGeneration.define_schema()
        inputs = {i.id: i for i in schema.inputs}
        inputs["carry_prefix_frames"].tooltip = inputs["carry_prefix_frames"].tooltip.replace(
            "less than window_frames", "less than max_window_frames (Auto) or window_frames (Manual)")
        inputs["prompt_schedule"].tooltip += (
            "\nAutomatic timing: write one action per line with no times at all, here or under 'Timeline:' in the "
            "conditioning prompt, and the video's length is divided between them. The console shows the times.")
        inputs["window_frames"].tooltip = "Manual: " + inputs["window_frames"].tooltip
        inputs["window_mode"] = io.Combo.Input(
            "window_mode", options=["Auto", "Manual"], default="Auto",
            tooltip="Auto (default): windows follow the timeline. Each line gets a window of its own, as long as that line "
                    "(plus the frames carried in), so every action or sentence is made whole inside one window. A line "
                    "under about 17 frames joins the next one. With no timeline, windows of max_window_frames are used. "
                    "Manual: every window has the same length, window_frames.")
        inputs["max_window_frames"] = io.Int.Input(
            "max_window_frames", default=124, min=22, max=3600, step=17,
            tooltip="Auto: the longest window (17k+5). 124 = 5.2 s. A longer line is split into windows of this length "
                    "plus a shorter one for the rest. Keep it inside what works natively for you.")
        schema.node_id = "MiniMaxH3LongGenerationV2"
        schema.display_name = "Minimax H3 Long Generation (mo-akkakk)"
        schema.inputs = [inputs[name] for name in (
            "model", "clip", "vae", "prompt_schedule",
            "window_mode", "max_window_frames", "window_frames", "short_final_window", "min_final_window_frames",
            "carry_mode", "carry_prefix_frames", "overlap_frames",
            "continuous_shot", "hard_cuts", "memory_frames", "voice_memory", "first_last_images",
            "keystone", "keystone_strength", "keystone_step", "skip_tail", "look_lock", "audio_fade_frames")]
        return schema

    @classmethod
    def execute(cls, model, prompt_schedule, window_mode, max_window_frames, window_frames, short_final_window,
                min_final_window_frames, carry_mode, carry_prefix_frames, overlap_frames, continuous_shot, hard_cuts,
                memory_frames, voice_memory, first_last_images, keystone, keystone_strength, keystone_step, skip_tail,
                look_lock, audio_fade_frames, clip=None, vae=None) -> io.NodeOutput:
        auto = window_mode == "Auto"
        return long_generation(model, clip, prompt_schedule, continuous_shot, max_window_frames if auto else window_frames,
                               min_final_window_frames if short_final_window and not auto else 0, carry_mode,
                               carry_prefix_frames, overlap_frames, first_last_images, skip_tail, keystone, keystone_step,
                               audio_fade_frames, hard_cuts, auto, memory_frames, voice_memory, vae, look_lock,
                               keystone_strength, late_join=True,
                               window_setting="max_window_frames" if auto else "window_frames", auto_time=True)


MAX_GUIDES = 16


class MiniMaxH3MultiGuide(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiGuide",
            display_name="Minimax H3 Multi Guide (mo-akkakk)",
            category="model/conditioning/minimax",
            search_aliases=["h3 add guide", "h3 multiple guides", "h3 keyframes", "minimax guide frames", "mo-akkakk"],
            description="Add Guide for MiniMax H3, for many guides in one node. Connect an image (or a clip) to guide_0 and a new "
                        "guide slot appears, each with its own frame_idx; audio guides work the same way with audio_frame_idx. "
                        "Each guide is anchored exactly like the native Add Guide node (an image and an audio at the same frame "
                        "become one guide, as in Add Guide), so this is the same as chaining one Add Guide per guide. "
                        "until_step: -1 = the guide is used for every step (default), N = only for the first N sampling "
                        "steps (it sets the composition, then the details are free; needs the model routed through this "
                        "node), 0 = the guide is switched off.",
            inputs=[
                io.Model.Input("model", optional=True,
                               tooltip="Only needed when a guide has an until_step of 1 or more: route the model through here "
                                       "(before or after the V2V / Long Generation node, either works) so the guide can be "
                                       "released after that step."),
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="The MiniMax H3 AV latent (from Reference to Video, Image to Video...)."),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE, needed when an image guide is connected."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE, needed when an audio guide is connected."),
                io.Autogrow.Input("guides", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("guide", optional=True,
                                         tooltip="An image, or a clip (anchored as a clip of 5, 22, 39... (17k+5) frames, cropped "
                                                 "down to that length; clips under 5 frames use their first image)."),
                    prefix="guide_", min=1, max=MAX_GUIDES)),
                io.Autogrow.Input("audios", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Audio.Input("audio", optional=True,
                                         tooltip="Soundtrack to anchor starting at its audio_frame_idx, cropped to the video's "
                                                 "remaining duration."),
                    prefix="audio_", min=1, max=MAX_GUIDES)),
            ] + [
                io.Int.Input("frame_idx_{}".format(i), default=0, min=-9999, max=9999,
                             tooltip="Frame to anchor guide_{} (or its clip's first frame) at. Negative values count from the end "
                                     "of the video: -1 = last frame.".format(i))
                for i in range(MAX_GUIDES)
            ] + [
                io.Int.Input("audio_frame_idx_{}".format(i), default=0, min=-9999, max=9999,
                             tooltip="Frame to start audio_{} at. Negative values count from the end of the video. Same frame as "
                                     "an image guide = one guide with both, like Add Guide with image and audio.".format(i))
                for i in range(MAX_GUIDES)
            ] + [
                io.Int.Input("until_step_{}".format(i), default=-1, min=-1, max=1000,
                             tooltip="For how many sampling steps guide_{} is used. -1 = every step (like Add Guide). "
                                     "N = only the first N steps of each run (each window has its own run), then it is left "
                                     "out: it sets the composition early and leaves the details free; needs the model routed "
                                     "through this node. 0 = never: the guide is switched off.".format(i))
                for i in range(MAX_GUIDES)
            ] + [
                io.Int.Input("audio_until_step_{}".format(i), default=-1, min=-1, max=1000,
                             tooltip="For how many sampling steps audio_{} is used. -1 = every step. N = only the first N "
                                     "steps of each run (needs the model routed through this node). 0 = never: the audio is "
                                     "switched off.".format(i))
                for i in range(MAX_GUIDES)
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, positive, latent, model=None, vae=None, audio_vae=None, guides=None, audios=None, **idx) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import FRAME_PER_TOKEN, MiniMaxH3AddGuide
        video = latent["samples"].tensors[0] if getattr(latent["samples"], "is_nested", False) else None
        frame_count = sum(FRAME_PER_TOKEN[k % 5] for k in range(video.shape[2])) if video is not None else 0
        resolve = lambda f: f if f >= 0 else frame_count + f
        images = [("guide_{}".format(i), idx.get("frame_idx_{}".format(i), 0), (guides or {}).get("guide_{}".format(i)),
                   idx.get("until_step_{}".format(i), -1)) for i in range(MAX_GUIDES)]
        sounds = [("audio_{}".format(i), idx.get("audio_frame_idx_{}".format(i), 0), (audios or {}).get("audio_{}".format(i)),
                   idx.get("audio_until_step_{}".format(i), -1)) for i in range(MAX_GUIDES)]
        images = [g for g in images if g[2] is not None]
        sounds = [a for a in sounds if a[2] is not None]
        if not images and not sounds:
            raise ValueError("Minimax H3 Multi Guide: connect an image to guide_0 (or an audio to audio_0)")
        # until_step 0 = switched off: the guide is left out entirely (it keeps its slot and frame_idx)
        images = [g for g in images if g[3] != 0]
        sounds = [a for a in sounds if a[3] != 0]
        if model is None:
            used = [g[0] for g in images + sounds if g[3] > 0]
            if used:
                raise ValueError("Minimax H3 Multi Guide: {} has an until_step, which needs the model routed through this node "
                                 "(model in -> model out). Connect it, or set until_step to -1 (every step).".format(", ".join(used)))
        jobs = []
        for name, f, image, until in images:
            # an audio guide at the same frame joins this image, like Add Guide with both inputs
            match = next((a for a in sounds if resolve(a[1]) == resolve(f)), None)
            if match is not None:
                sounds.remove(match)
                jobs.append((name + " + " + match[0], f, image, match[2], until, match[3]))
            else:
                jobs.append((name, f, image, None, until, -1))
        jobs += [(name, f, None, audio, -1, until) for name, f, audio, until in sounds]
        for name, f, image, audio, v_until, a_until in jobs:
            before = keyframe_counts(positive)
            try:
                positive = MiniMaxH3AddGuide.execute(positive=positive, latent=latent, frame_idx=f, vae=vae,
                                                     audio_vae=audio_vae, image=image, audio=audio).args[0]
            except ValueError as e:
                raise ValueError("Minimax H3 Multi Guide, {}: {}".format(name, e)) from e
            # tags hold the step count to release at; -1 (every step) is stored as 0 = never released
            positive = tag_new_keyframes(positive, before, max(v_until, 0) if image is not None else 0,
                                         max(a_until, 0) if audio is not None else 0)
        if model is not None:
            model = apply_until(model)
        return io.NodeOutput(positive, model)


class MiniMaxH3V2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3V2V",
            display_name="Minimax H3 V2V Temporal Window & Spatial Tiles (mo-akkakk)",
            category="model/patch/minimax",
            search_aliases=["h3 temporal window", "h3 spatial tiles", "h3 long video", "h3 prefix", "minimax overlap",
                            "context windows", "mo-akkakk"],
            description="Put after the model, and route the CLIP through it into Reference to Video. Samples the video as "
                        "temporal windows, one after another, each continuing from the previous one (prefix: the previous "
                        "window's last frames are put into the next window as frozen frames, so the hand-off is exact), and "
                        "optionally as spatial tiles, each following its crop of the plate. Works with KSampler and "
                        "SamplerCustomAdvanced.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip", optional=True,
                              tooltip="Route the CLIP through here into Reference to Video so each window (and tile) re-encodes "
                                      "the prompt with only its own slice of <Video N>. Strongly recommended."),
                io.Image.Input("plate", optional=True,
                               tooltip="Optional, for tiles: the full-resolution version of the video you feed as ref_video_0 "
                                       "(same frames, same order, at least as long). Each tile's plate piece is then cut from it "
                                       "exactly and at full detail. Needs vae. See plate_scale."),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE, used with plate to encode each tile's plate piece."),
                io.Boolean.Input("temporal_windows", default=True,
                                 tooltip="Split the shot into temporal windows. Off = the whole length runs as one native H3 pass."),
                io.Int.Input("window_frames", default=124, min=22, max=3600, step=17,
                             tooltip="Frames per window (17k+5), including the carried frames. Keep it inside what works "
                                     "natively for you, e.g. <= 192."),
                io.Boolean.Input("short_final_window", default=False,
                                 tooltip="Let the last window be shorter than window_frames instead of pulling it back to full length."),
                io.Int.Input("min_final_window_frames", default=22, min=5, max=3600, step=17,
                             tooltip="With short_final_window on: the last window is never shorter than this (17k+5)."),
                io.Combo.Input("carry_mode", options=["prefix", "carry_frames"], default="prefix",
                               tooltip="How each window continues from the previous one. "
                                       "prefix (default): the previous window's last carry_prefix_frames are put into the start "
                                       "of the next window as frozen frames. They are not generated again, so the hand-off is "
                                       "exact (no crossfade, no ghosting at the join) and they add no extra tokens. "
                                       "carry_frames: the 1.4.0 method. Windows overlap by overlap_frames, the next window "
                                       "regenerates the overlap guided by the previous window's last carry_prefix_frames "
                                       "(extra tokens), and the two versions are crossfaded."),
                io.Int.Input("carry_prefix_frames", default=22, min=5, max=1000, step=17,
                             tooltip="prefix: how many frames of the previous window start the next one, frozen (5, 22, 39...). "
                                     "Must be less than window_frames. "
                                     "carry_frames: how many of the overlap frames guide the next window (capped at overlap_frames)."),
                io.Int.Input("overlap_frames", default=22, min=5, max=1000, step=17,
                             tooltip="carry_mode = carry_frames only: frames shared by neighbouring windows (5, 22, 39...). "
                                     "The next window regenerates them and they are crossfaded."),
                io.Boolean.Input("spatial_tiles", default=False,
                                 tooltip="Split each window into overlapping tiles, for stage 1 or stage 2. Each tile follows its "
                                         "crop of the plate. Without a reference video, a full-denoise pass in tiles repeats the subject."),
                io.Float.Input("plate_scale", default=1.0, min=0.25, max=1.0, step=0.05,
                               tooltip="Only with the plate input connected. Size of each tile's plate piece relative to the tile. "
                                       "1.0 = full detail (slowest). 0.5 = a quarter of the reference tokens, much faster, "
                                       "still exactly aligned."),
                io.Combo.Input("tile_carry", options=["sync", "own_tile", "blended"], default="sync",
                               tooltip="How tiles are sampled and continued. sync (recommended) = all tiles take every sampling step "
                                       "together and their overlaps are averaged after each step, so neighbouring tiles agree "
                                       "(no ghosting on fast motion); each window continues from the agreed picture. "
                                       "own_tile = each tile is sampled on its own, blended at the end, and continues from its own "
                                       "frames. blended = like own_tile but continues from the blended picture."),
                io.Combo.Input("tile_audio", options=["generate_once", "keep_input"], default="generate_once",
                               tooltip="With tiles: generate_once = use the soundtrack generated by the first tile. "
                                       "keep_input = output the incoming audio latent untouched (stage 2, when stage 1's audio is final)."),
                io.Combo.Input("tile_mode", options=["tile_size", "tile_count"], default="tile_size",
                               tooltip="How tiles are set. tile_size: use tile_width / tile_height (pixels). tile_count: split the "
                                       "frame into tiles_across x tiles_down tiles. Both use tile_overlap."),
                io.Int.Input("tile_width", default=960, min=256, max=16384, step=32,
                             tooltip="Tile width in pixels (tile_mode = tile_size)."),
                io.Int.Input("tile_height", default=544, min=256, max=16384, step=32,
                             tooltip="Tile height in pixels (tile_mode = tile_size)."),
                io.Int.Input("tiles_across", default=2, min=1, max=16,
                             tooltip="With tile_mode = tile_count: number of tiles horizontally."),
                io.Int.Input("tiles_down", default=2, min=1, max=16,
                             tooltip="With tile_mode = tile_count: number of tiles vertically."),
                io.Int.Input("tile_overlap", default=256, min=0, max=8192, step=32,
                             tooltip="Pixels shared by neighbouring tiles, used in both tile modes."),
                io.Boolean.Input("crop_ref_images_per_tile", default=True,
                                 tooltip="With tiles, crop <Picture N> to each tile too. On when the picture is a frame of this "
                                         "shot; off for character/style references."),
                io.Boolean.Input("color_match", default=False,
                                 tooltip="Remove a small colour/brightness offset (per-channel median, clamped) between tiles "
                                         "(own_tile/blended) and between a window and the previous one over their overlap."),
                io.Boolean.Input("skip_tail", default=False,
                                 tooltip="Drop the last 17 frames of each window (not the last one) before the next window carries on from it. H3's "
                                         "final frames are slightly softer and its motion winds down there; with this on, the next window "
                                         "starts 17 frames earlier, carries the good frames before them and makes those 17 again in "
                                         "its strong middle. Costs about 10% more time on long videos (more windows). No effect with one window."),
            ],
            outputs=[io.Model.Output(), io.Clip.Output()],
        )

    @classmethod
    def execute(cls, model, temporal_windows, window_frames, short_final_window, min_final_window_frames, carry_mode,
                carry_prefix_frames, overlap_frames, spatial_tiles, plate_scale, tile_carry, tile_audio, tile_mode,
                tile_width, tile_height, tiles_across, tiles_down, tile_overlap, crop_ref_images_per_tile, color_match,
                skip_tail=False, clip=None, plate=None, vae=None) -> io.NodeOutput:
        if carry_mode == "prefix":
            if temporal_windows and carry_prefix_frames >= window_frames:
                raise ValueError("Minimax H3 V2V: carry_prefix_frames ({}) must be less than window_frames ({}), so each "
                                 "window has new frames to make.".format(carry_prefix_frames, window_frames))
            overlap, carry, mode = carry_prefix_frames, 0, "prefix"
        else:
            overlap, mode = overlap_frames, "guide"
            carry = carry_prefix_frames if carry_prefix_frames < overlap_frames else 0
        wrapper = WindowsWrapper(window_frames if temporal_windows else 0, overlap, True,
                                 tile_height // 16 if spatial_tiles else 0, tile_width // 16 if spatial_tiles else 0,
                                 tile_overlap // 16, crop_ref_images_per_tile,
                                 min_final_window_frames if short_final_window else 0,
                                 tile_audio, color_match, tile_carry, plate if spatial_tiles else None, vae, plate_scale,
                                 tile_counts=(tiles_across, tiles_down) if spatial_tiles and tile_mode == "tile_count" else None,
                                 carry_frames=carry, carry_mode=mode, skip_tail=skip_tail, skip_kept=True)
        return io.NodeOutput(apply(model, wrapper), recording_clip(clip) if clip is not None else None)


class MiniMaxH3ReferenceToVideoHiRes(io.ComfyNode):
    """The native MiniMax H3 Reference to Video, plus ref_video_size: 'match' gives the DiT the reference
    videos at the generation's size instead of the native ~1 MP canvas."""

    @classmethod
    def define_schema(cls):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        schema = MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = "MiniMaxH3ReferenceToVideoHiRes"
        schema.display_name = "Minimax H3 Reference to Video HiRes (mo-akkakk)"
        schema.description = ("MiniMax H3 Reference to Video with one extra setting, ref_video_size. native = exactly the "
                              "native node (reference videos at a 768-short-edge canvas, about 1 MP). match = above that, "
                              "the reference videos are given to the model at the generation's pixel area (keeping their "
                              "aspect, never upscaled), for more detail at 2 MP and up. The text encoder sees them as "
                              "in the native node either way.")
        at = next(k for k, i in enumerate(schema.inputs) if i.id == "ref_image_size") + 1
        schema.inputs.insert(at, io.Combo.Input(
            "ref_video_size", options=["native", "match"], default="native",
            tooltip="native: reference videos at the native ~1 MP canvas (768 short edge), as in MiniMax H3 Reference to "
                    "Video. match: when the generation is larger, each reference video is given to the model at the "
                    "generation's pixel area instead (keeping its aspect, never upscaled beyond the source). More detail "
                    "to follow at 2 MP and up, but more reference tokens (slower, more memory) and larger than the size "
                    "H3's reference pipeline uses. Needs vae."))
        return schema

    @classmethod
    def execute(cls, ref_video_size="native", **kwargs) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        videos = [v for v in (kwargs.get("ref_videos") or {}).values() if v is not None]
        if ref_video_size != "match" or kwargs.get("vae") is None or not videos:
            return io.NodeOutput(*MiniMaxH3ReferenceToVideo.execute(**kwargs).args[:2])
        # one encode per video, straight at the larger size: the native node encodes through a stand-in VAE
        stand_in = BigVideoVAE(kwargs["vae"], videos, kwargs["width"], kwargs["height"])
        cond, latent = MiniMaxH3ReferenceToVideo.execute(**dict(kwargs, vae=stand_in)).args[:2]
        cond = set_video_block_sizes(cond, stand_in.sizes)
        for k, (w, h) in enumerate(stand_in.sizes):
            logging.info("Minimax H3 Reference to Video HiRes: reference video {} given to the model at {}x{}".format(k + 1, w, h))
        return io.NodeOutput(cond, latent)


class MiniMaxH3ExtendVideo(io.ComfyNode):
    """Extend a video: the clip (and its audio) is put into the start of the latent as frozen frames, which the
    sampler keeps exactly as they are; the rest of the video is generated to continue from them."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ExtendVideo",
            display_name="Minimax H3 Extend Video (prefix) (mo-akkakk)",
            category="model/latent/minimax",
            description="Extend a video, after it, before it, or both. Put between Image to Video (or Reference to "
                        "Video) and the sampler. The clip is encoded into the latent as frozen frames (noise mask 0), with "
                        "its audio: at the start (extend after), at the end (extend before), or at a custom frame_idx (0, "
                        "17, 34...). It is kept as it is (not regenerated) and the rest is generated around it. Set the "
                        "length on Image to Video to the clip plus the extension, and leave its first_frame empty. Use a "
                        "clip of 17k+5 frames (39, 56, 73...) for an exact fit; a longer one is trimmed on its far side and "
                        "the seam side is kept. frozen_frames and clip_start say exactly where it is. Works with any sampler.",
            inputs=[
                io.Latent.Input("latent", tooltip="The MiniMax H3 latent from Image to Video, Reference to Video or Empty MiniMax H3 AV Latent."),
                io.Vae.Input("vae", optional=True, tooltip="The MiniMax H3 video VAE. Needed when a video is connected (video, video_2...), "
                                                           "not for clip_latent."),
                io.Image.Input("video", optional=True, tooltip="The clip to extend (its frames). Resized to the latent's size if needed. Or connect clip_latent instead."),
                io.Audio.Input("audio", optional=True, tooltip="The clip's audio, frozen with it. Without it, audio is generated for the whole video."),
                io.Vae.Input("audio_vae", optional=True, tooltip="The MiniMax H3 audio VAE, needed with audio."),
                io.Latent.Input("clip_latent", optional=True,
                                tooltip="Instead of video: the clip as an H3 latent, e.g. one you generated and saved. Used as it "
                                        "is, so it is not decoded and encoded again (no softening). Its audio comes with it. "
                                        "Must be the same size as the video you generate."),
                io.Combo.Input("position", options=list(POSITIONS), default=POSITIONS[0],
                               tooltip="Where the clip goes. start: at the start, the rest is generated after it. end: at the "
                                       "end, the rest is generated before it (a lead-in that arrives at your clip). custom: "
                                       "the clip starts at frame_idx, with new frames before and after."),
                io.Int.Input("frame_idx", default=0, min=0, max=100000, step=17,
                             tooltip="position = custom: the frame where the clip starts. Clips start on H3's 17-frame "
                                     "blocks, so it steps 0, 17, 34, 51..."),
                io.Autogrow.Input("videos", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("video", optional=True,
                                         tooltip="Another clip to freeze, with its own position and frame_idx. Connect one "
                                                 "and the next slot appears."),
                    names=["video_{}".format(k) for k in range(2, MAX_EXTRA_CLIPS + 2)], min=1)),
                io.Autogrow.Input("audios", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Audio.Input("audio", optional=True,
                                         tooltip="The audio of the clip with the same number (audio_2 goes with video_2)."),
                    names=["audio_{}".format(k) for k in range(2, MAX_EXTRA_CLIPS + 2)], min=1)),
            ] + [
                io.Combo.Input("position_{}".format(k), options=list(POSITIONS), default=POSITIONS[2],
                               tooltip="Where video_{} goes: start, end, or custom (it starts at frame_idx_{}).".format(k, k))
                for k in range(2, MAX_EXTRA_CLIPS + 2)
            ] + [
                io.Int.Input("frame_idx_{}".format(k), default=0, min=0, max=100000, step=17,
                             tooltip="position_{} = custom: the frame where video_{} starts (0, 17, 34...).".format(k, k))
                for k in range(2, MAX_EXTRA_CLIPS + 2)
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Int.Output(display_name="frozen_frames", tooltip="Frames kept from the clip (its length on H3's 17k+5 grid)."),
                io.Int.Output(display_name="clip_start", tooltip="The frame where the clip starts in the result. Your original clip covers clip_start to clip_start + frozen_frames - 1; everything else is generated."),
            ],
        )

    @classmethod
    def execute(cls, latent, vae=None, video=None, audio=None, audio_vae=None, position=POSITIONS[0], frame_idx=0,
                clip_latent=None, videos=None, audios=None, **more) -> io.NodeOutput:
        if vae is None and (video is not None and clip_latent is None or any(v is not None for v in (videos or {}).values())):
            raise ValueError("Minimax H3 Extend Video: connect vae (the MiniMax H3 video VAE) to use video; only "
                             "clip_latent works without it.")
        clips = []
        if video is not None or clip_latent is not None:
            clips.append({"name": "the clip" if not videos else "clip 1", "video": video, "latent": clip_latent,
                          "audio": audio, "position": position, "frame_idx": frame_idx})
        for k in range(2, MAX_EXTRA_CLIPS + 2):
            v = (videos or {}).get("video_{}".format(k))
            a = (audios or {}).get("audio_{}".format(k))
            if v is None:
                if a is not None:
                    logging.warning("Minimax H3 Extend Video: audio_{} has no video_{}; it is not used.".format(k, k))
                continue
            clips.append({"name": "video_{}".format(k), "video": v, "audio": a,
                          "position": more.get("position_{}".format(k), POSITIONS[2]),
                          "frame_idx": more.get("frame_idx_{}".format(k), 0)})
        if not clips:
            raise ValueError("Minimax H3 Extend Video: connect a clip to video (frames) or clip_latent (an H3 latent).")
        out, placed = freeze_clips(latent, vae, clips, audio_vae)
        return io.NodeOutput(out, placed[0][2], placed[0][1])


def timeline_videos():
    """The video_1.. and audio_1.. inputs, the same on both timeline nodes (the editor copies the links across)."""
    return [
        io.Autogrow.Input("videos", optional=True, template=io.Autogrow.TemplateNames(
            input=io.Image.Input("video", optional=True, tooltip="A video for the timeline, at 24 fps. Connect one and the "
                                                                 "next slot appears."),
            names=["video_{}".format(k) for k in range(1, MAX_VIDEOS + 1)], min=1)),
        io.Autogrow.Input("audios", optional=True, template=io.Autogrow.TemplateNames(
            input=io.Audio.Input("audio", optional=True, tooltip="The sound of the video with the same number."),
            names=["audio_{}".format(k) for k in range(1, MAX_VIDEOS + 1)], min=1)),
    ]


def numbered(slots):
    return {int(k.rsplit("_", 1)[-1]): v for k, v in (slots or {}).items() if v is not None}


class MiniMaxH3TimelineEditor(io.ComfyNode):
    """Cut videos on a timeline: the parts you keep are frozen, the gaps are generated."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TimelineEditor",
            display_name="Minimax H3 Video Regenerate/Extend (mo-akkakk)",
            category="model/latent/minimax",
            search_aliases=["h3 timeline", "h3 timeline editor", "h3 regenerate part", "h3 video editor", "mo-akkakk"],
            description="Cut your videos on a timeline and regenerate only the parts you choose. Put between Image to Video "
                        "(or Reference to Video) and the sampler. Open timeline editor reads the videos and opens the editor: "
                        "split a clip, mark a part to regenerate, move and trim the rest. The parts you keep are frozen with "
                        "their sound, as in Extend Video, and H3 generates the gaps. The timeline sets the video's length, "
                        "so the length on Image to Video does not matter; leave its last_frame empty.",
            inputs=[
                io.Latent.Input("latent", tooltip="The MiniMax H3 latent from Image to Video, Reference to Video or Empty MiniMax H3 AV Latent. Its width and height are used; the length comes from the timeline."),
                io.Vae.Input("vae", tooltip="The MiniMax H3 video VAE."),
                io.Vae.Input("audio_vae", optional=True, tooltip="The MiniMax H3 audio VAE, needed to keep the videos' sound."),
            ] + timeline_videos() + [
                io.String.Input("timeline", default="", socketless=True, tooltip="Written by the timeline editor."),
            ],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(cls, latent, vae, audio_vae=None, videos=None, audios=None, timeline="") -> io.NodeOutput:
        return io.NodeOutput(build(latent, vae, timeline, numbered(videos), numbered(audios), audio_vae))


class MiniMaxH3TimelineRead(io.ComfyNode):
    """Not for use in a workflow: the editor's button queues it to read the videos connected to Video Regenerate/Extend."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TimelineRead",
            display_name="Minimax H3 Video Regenerate/Extend: read videos (internal) (mo-akkakk)",
            category="model/latent/minimax",
            description="Used by the button of Video Regenerate/Extend. You do not need to add it.",
            is_dev_only=True,
            is_output_node=True,
            inputs=timeline_videos(),
            outputs=[],
        )

    @classmethod
    def execute(cls, videos=None, audios=None) -> io.NodeOutput:
        return io.NodeOutput(ui={"h3_timeline": read_videos(numbered(videos), numbered(audios))})


class MiniMaxH3WindowExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3TemporalWindow, MiniMaxH3LongGeneration, MiniMaxH3LongGenerationV2, MiniMaxH3MultiGuide,
                MiniMaxH3V2V, MiniMaxH3ReferenceToVideoHiRes, MiniMaxH3ExtendVideo, MiniMaxH3TimelineEditor,
                MiniMaxH3TimelineRead]


WEB_DIRECTORY = "./js"  # tile_mode_ui.js: chosen tile_mode's settings only; multi_guide_ui.js: one frame_idx per guide


async def comfy_entrypoint() -> MiniMaxH3WindowExtension:
    return MiniMaxH3WindowExtension()
