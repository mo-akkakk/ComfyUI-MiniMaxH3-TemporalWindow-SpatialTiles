![Minimax H3 V2V Temporal Window & Spatial Tiles node](node.png)

# Minimax H3 V2V Temporal Window & Spatial Tiles

by Mohamed ([mo-akkakk](https://registry.comfy.org/publishers/mo-akkakk))

🎬 **Examples and more workflows: [civitai.com/user/mo_akkakk](https://civitai.com/user/mo_akkakk)**

## ✍️ New: let Claude, ChatGPT or any other AI write your Long Generation prompts

> [!TIP]
> **[Get the prompting skill: SKILL.md](skills/h3-long-generation-prompting/SKILL.md)**
>
> One file that teaches an AI assistant how the Long Generation node reads a prompt. Give it your idea and it writes the full prompt, with the timeline and the settings to use: one long take, silent, dialogue, first / last frame, reference pictures, previs, several shots, or extending a video.

- **In any chat** (Claude, ChatGPT, Gemini, a local model): open the file above, click **Download raw file**, attach it to your chat and write: *"Follow this skill. I want a 14 second shot of..."* Say which pictures or videos you connect, and what each one shows.
- **As an installed skill** (Claude, Claude Code, Codex and other tools that support skills): add the folder `skills/h3-long-generation-prompting`, or run
  ```
  npx skills add https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles --skill h3-long-generation-prompting
  ```

[![MiniMax H3 Temporal Windows & Spatial Tiles Custom node Explained + latest update 1.6.1](https://img.youtube.com/vi/eMlx5tz02q8/hqdefault.jpg)](https://www.youtube.com/watch?v=eMlx5tz02q8)

▶ [MiniMax H3 Temporal Windows & Spatial Tiles Custom node Explained + latest update 1.6.1](https://www.youtube.com/watch?v=eMlx5tz02q8)

[![MiniMax H3 V2V Masterclass](https://img.youtube.com/vi/_lVzzLr9aC4/hqdefault.jpg)](https://www.youtube.com/watch?v=_lVzzLr9aC4)

▶ [MiniMax H3 V2V Masterclass](https://www.youtube.com/watch?v=_lVzzLr9aC4)

Long and high-resolution video-to-video for the **open-weights MiniMax H3** in native ComfyUI. It is one node that goes after the model:

- **Temporal windows:** a long shot is generated as windows, one after another, each one starting from the last frames of the previous one.
- **Spatial tiles:** a big frame is generated as overlapping tiles, each following its own part of your plate (the reference video).

Both work in stage 1 (full denoise) and stage 2 (low-denoise refine).

Nothing inside the model is patched: every window and tile is an ordinary native H3 run. With one window and no tiles, the output is bit-identical to the plain native workflow.

**Click a headline to open it.**

<details>
<summary><h2>Nodes in this pack</h2></summary>

- **Minimax H3 V2V Temporal Window & Spatial Tiles**: long and high-resolution video-to-video, in windows and tiles. See [V2V Temporal Window & Spatial Tiles node](#v2v-temporal-window--spatial-tiles-node).
- **Minimax H3 Long Generation**: long videos from text, a first frame or reference pictures, with a prompt timeline so the story moves forward. It can also follow a reference video. See [Long Generation node](#long-generation-node-text--image-to-video).
- **Minimax H3 Video Regenerate/Extend**: cut videos on a timeline and regenerate only the parts you choose. See [Video Regenerate/Extend node](#video-regenerateextend-node).
- **Minimax H3 Extend Video**: extend an existing clip after it, before it or both, the clip kept as it is. See [Extend Video node](#extend-video-node).
- **Minimax H3 Reference to Video HiRes**: the native Reference to Video with full-size reference videos above 1 MP. See [Reference to Video HiRes node](#reference-to-video-hires-node).
- **Minimax H3 Multi Guide**: many guide frames in one node. See [Multi Guide node](#multi-guide-node).
- **Minimax H3 V2V Temporal Window & Spatial Tiles OLD**: the 1.4.0 V2V node, kept for saved workflows.
- **Minimax H3 Long Generation OLD**: the Long Generation node up to 1.15.2, kept for saved workflows.

</details>

<details>
<summary><h2>What's new</h2></summary>

**1.16.3**
- New **prompting skill** for the Long Generation node: a file you give to Claude, ChatGPT or another AI assistant, so that it can write your prompts and settings. See [SKILL.md](skills/h3-long-generation-prompting/SKILL.md). The nodes are unchanged.

**1.16.2**
- **Long Generation, Long Generation OLD and V2V skip windows that are completely frozen** (Extend Video, Video Regenerate/Extend), so extending a clip is faster. Example: a 15 s video whose first 10.6 s are kept makes 1 window instead of 5. The V2V OLD node is unchanged.
- The kept part needs its sound connected too. Without it, H3 makes new sound for that part, so its windows still run.
- **Extend Video:** `vae` is optional when you use `clip_latent`. It is only needed when you connect a video.
- `audio_fade_frames` (off by default) no longer changes the kept sound inside skipped windows.
- The Long Generation prompting guide is rewritten. See [Writing the prompt](#writing-the-prompt).

**1.16.1**
- Example workflows: in the two De-Smear workflows, the De-Smear and De-Rope passes now take the model from before the Long Generation node, with the LoRAs. Before, they went through Long Generation too. In your own copy, connect the LoRAs before Long Generation, and connect the guiders and schedules of those two groups to the last LoRA. The node itself is the same as in 1.16.0.

**1.16.0**
- **New Long Generation node**, with its settings in a clearer order. `window_mode` replaces the `auto_windows` switch: **Auto** (the default) makes one window per timeline line and shows only `max_window_frames`; **Manual** makes windows of a fixed length and shows `window_frames`, `short_final_window` and `min_final_window_frames`.
- New node: **automatic timing**. Write one action per line without times, under `Timeline:` in the prompt box or in `prompt_schedule`, and the node divides the video's length between them. See [Automatic timing](#automatic-timing).
- **Saved workflows keep working:** the node you had is now called **Minimax H3 Long Generation OLD** and makes the same windows as before. To move to the new node, add it and enter your settings again.
- New node, Auto: a line that starts just one frame before a possible window end (such as `3s`, frame 72, with a possible end at frame 73) now starts its window there, 0.04 s late. Before, and still in the OLD node, that window started 17 frames earlier, up to 0.67 s before the line.
- Example workflows: the two De-Smear workflows use the new Long Generation node.

**1.15.2**
- Long Generation, fixed windows: a long action without speech is told to every window it runs through again, as before 1.8.0. Since then only the window where it started was told, so the next window had nothing to go on with and H3 could jump back to the opening view at the window join. In two test renders the jumps this caused were gone. Spoken lines are still told to one window only.
- `auto_windows`: each window is also told the silent action in its carried frames (`[0s-0.9s] the foot lands`, then its own line), so H3 knows what is already in the shot. Not tried in a full render yet.
- Good to know: a long silent action can start again after a window join. Split it into lines that each say what happens then, and keep camera moves and "the first frame" in the timeline, not in the scene text, because every window is told the scene.

**1.15.1**
- Long Generation after kept footage (Video Regenerate/Extend, Extend Video): a timeline line that starts before the kept part ends, but lies mostly in the part to make, is no longer left out. It now starts where the kept part ends, so the times need not match exactly (`[3.4s-7s]` when the kept part ends at 3.54 s). Lines that lie mostly in the kept part are still left out, so nothing is said twice.
- `auto_windows` after kept footage (Video Regenerate/Extend, Extend Video): a line written right where the kept part ends (`3.5s` when it ends at 3.54 s) and too long for one window still left its second window without a line, so H3 could cut to something else there. That window is now told that the same shot goes on.

<details>
<summary><b>Read more: older versions</b></summary>

**1.15.0**
- New node: **Minimax H3 Video Regenerate/Extend** — cut your videos on a timeline and regenerate only the parts you choose. See [Video Regenerate/Extend node](#video-regenerateextend-node).
- Long Generation: new **`look_lock`** — against the slow drift of colour and brightness over many windows. Each finished window is compared with the first window of its shot, and its shift in colour and light is taken off before the next window carries on from it. Made for one long shot. Off by default, and no extra time or VRAM to speak of. See [Look lock](#look-lock).
- `auto_windows`: a line too long for one window was cut in two, and the second window was told nothing at all, so H3 filled it with something of its own (extra speech, other people, another shot). It is now told that the same shot goes on, without speech. For a spoken line, the console also says which `window_frames` keeps it whole.
- Long Generation: new **`keystone_strength`** for `keystone`. `normal` (default) is the keystone as it was; `strong` shows each later window the opening of window 1 in place of all its carried frames except the last 8.

**1.14.0**
- Long Generation: new **`memory_frames`** — later windows are given stills from earlier in the video as reference pictures, so they remember people, clothes and places that are no longer in the carried frames. Connect the video VAE to the node's new `vae` input so the text encoder sees the stills too. Off by default. See [Memory](#memory).
- Long Generation: new **`voice_memory`** — someone who speaks again in a later window is given their own earlier voice as reference audio. No audio VAE needed. Off by default.
- `auto_windows`: a line now starts exactly where its window's new frames start. Windows can only end on H3's 17-frame grid, so up to 16 frames before a line's time had no instruction, and H3 could fill them with a shot of its own.
- `auto_windows` with `hard_cuts`: a shot no longer gets an extra short window without a line just before the next cut.
- `hard_cuts`: "Hard cut." with a full stop is removed cleanly from the shot's prompt.
- Timeline: an action that starts right where a window ends is no longer lost. Neither window was told it (with the default settings, an action at `8.7s`); now the next window gets it.
- New example workflow: `Minimax-H3 R2V + Video Extend.json` (see [Example workflows](#example-workflows)).
- `hard_cuts` with **Image to Video**: lines and scene sentences that name `<Picture 1>` or `<Picture 2>` (the first / last image) are no longer left out of the prompts, which could leave a shot with no line at all.

**1.13.0**
- Long Generation: new **`auto_windows`** option — windows follow the timeline: each line gets a window of its own, as long as that line, so a short action gets a short window and every action or sentence is made whole inside one window instead of being cut at a window join. `window_frames` becomes the longest window: a longer line is split into windows of that length plus a shorter one for the rest. Windows still carry on from each other as usual. Works with `prompt_schedule` and with a timeline in the prompt box, and inside each shot with `hard_cuts`. See [Auto windows](#auto-windows).
- Extend Video: **several clips** — connect `video_2`, `video_3`… (with `audio_2`, `audio_3`… for their sound), each with its own `position` (start, end or custom) and `frame_idx`. All clips are frozen at their places and everything between them is generated. Overlapping clips are refused with a clear message.
- Extend Video: clips can now be **17k frames** (whole 17-frame blocks: 17, 34, 51…) as well as 17k+5, so less of a clip is trimmed (a 36-frame clip keeps 34 instead of 22). A clip at the `end` is still 17k+5, like the video.

**1.12.0**
- Long Generation `hard_cuts`: **each shot gets only the reference pictures it uses.** A picture named in the timeline lines (`<Picture 1>` in shot 1's line) is given only to the shots whose lines name it; a picture named only in the scene text (the room, a style frame) is shared by every shot. In each shot's prompt the pictures are renumbered from `<Picture 1>`, and scene sentences about the other characters are left out. Before, every shot saw every character sheet, and H3 tended to put all of them — or copies of them — into every shot. The console lists which pictures each shot got. Reference videos and audio are not changed.

**1.11.0**
- Long Generation: new **`hard_cuts`** option for a video made of several shots (thanks to Network-Guy8 for the report, #2). Timeline lines that start with `cut:`, `[Shot N]` or `hard cut` start a new shot: a new window starts exactly there (snapped to the nearest 17-frame block), and nothing is carried across the cut — no frozen frames, no crossfade, no audio — so the new shot starts fresh instead of continuing the last one. Within a shot, windows carry on as usual. Each window is told only its own shot's lines, with the cut marker removed. Off by default. See [Several shots](#several-shots-hard_cuts).

**1.10.0** — fixes for long videos. All new settings are at the end of each node and off by default, so saved workflows give the same result.
- V2V and Long Generation: **`skip_tail`** — drop the last 17 frames of each window before the next window carries on, because H3's final frames are slightly softer and its motion winds down there. The next window starts 17 frames earlier, carries the good frames before them and makes those 17 again in its strong middle. About 10% more time on long videos.
- Long Generation: **`keystone`** + **`keystone_step`** — against the slow drift of colour, light and sharpness over many windows: every later window is shown window 1's first frame (made before any drift) in place of its own first frame, from `keystone_step` on. The window's real frames are not changed. Needs `carry_mode` = prefix.
- Long Generation: **`audio_fade_frames`** — the last frames of the carried audio are partly regenerated, more toward the join, so the sound hands over smoothly instead of switching at one point. Try 7 if you hear a pop at window joins.
- Extend Video: optional **`clip_latent`** input — give the clip as an H3 latent (e.g. one you generated) instead of frames: it is used as it is, with its audio, so it is not decoded and encoded again (no softening). `video` is now optional (connect one of the two).

**1.9.0**
- Extend Video: new `position` setting — `start (extend after)` (as before, the default), `end (extend before)`, or `custom` with a `frame_idx` that steps in 17s (0, 17, 34…) for a clip with new frames on both sides. New `clip_start` output: the frame where the clip starts. A clip that is not 17k+5 frames now keeps its seam side (the side that meets the generated part). Saved workflows keep working. See [Extend Video node](#extend-video-node).
- Fix: a clip shorter than 5 frames no longer stops the node with an error.

**1.8.0**
- New node: **Minimax H3 Extend Video (prefix) (mo-akkakk)** — extend an existing clip. The clip and its audio are put into the start of the latent as frozen frames, kept exactly as they are (not regenerated), and the rest of the video continues from them. Works with any sampler and with Long Generation. See [Extend Video node](#extend-video-node).
- Long Generation: a window's timeline now lists only the actions still to come. An action (or spoken line) that started before the window's new frames was already done by an earlier window, and is left out — before, it was listed again, so each window repeated it (the same sentence said two or three times). See [Writing the prompt](#writing-the-prompt).

**1.7.1** — no node changes. 1.6.1 and 1.7.0 were held back by the Comfy Registry's automatic scan, so ComfyUI-Manager did not list them; 1.7.1 is the same as 1.7.0 and installs normally. (The test script's GPU switch is now `--gpu` instead of an environment variable.)

**1.7.0** — new node: **Minimax H3 Reference to Video HiRes**
- The native Reference to Video node gives the model every reference video at about 1 MP (768 short edge), whatever your output size. The HiRes node is the same node with one extra setting, **`ref_video_size`**: `native` (default) = exactly the native node; **`match`** = at outputs above ~1 MP, the reference video reaches the model at your generation size (e.g. 1920x1088 instead of 1344x768). In a first 1920x1080 test it followed the input clearly more closely (edge match 0.58 vs 0.50, about 9% sharper, no offset). See [Reference to Video HiRes node](#reference-to-video-hires-node).

**1.6.1** — fix: `prefix` carry stopped at window 2 with *"Expected all tensors to be on the same device, cuda:0 and cpu"* when the workflow had no noise mask of its own (seen with Long Generation; the V2V node is fixed too).

**1.6.0** — prefix carry in **Long Generation**, and **until_step** in **Multi Guide**
- **Long Generation** now has the same `carry_mode` as the new V2V node, with **`prefix`** as the default: the previous window's last `carry_prefix_frames` (39 by default) start the next window as frozen frames, for an exact hand-off with no extra tokens. `carry_frames` is the 1.5.0 method.
- Its settings are reorganized like the new V2V node, and the `carry_overlap` switch is gone (carrying is always on). ⚠️ **Saved Long Generation workflows load with shifted values**: re-add the node, or switch to 1.5.0 in the Manager (*Switch Ver*) to read your old settings, then update. For exactly the 1.5.0 result, use `carry_mode` = `carry_frames` with `carry_prefix_frames` and `overlap_frames` both set to your old `overlap_frames`.
- **Multi Guide** has a per-guide **`until_step`** (image and audio guides): for how many sampling steps the guide is used. `-1` (default) = every step, as before; `N` = only the first N steps of each run, then it is left out, so it sets the composition and leaves the details free (needs the new optional **model** input and output: route the model through the node, before or after the V2V / Long Generation node); `0` = the guide is switched off without unplugging it. See [Multi Guide node](#multi-guide-node).
- The V2V nodes are unchanged.

**1.5.0** — a new V2V node with **prefix carry**, and the old one kept as **OLD**
- **Minimax H3 V2V Temporal Window & Spatial Tiles** is now a new node with tidier settings and a new way to join windows, `carry_mode` = **`prefix`** (the default): the previous window's last frames are put into the start of the next window as frozen frames. They are not generated again, so the hand-off is exact: no crossfade, no ghosting at the join, and no extra tokens (less memory, and faster than the old method in testing). The old method is still there as `carry_mode` = `carry_frames`.
- The 1.4.0 node is renamed **Minimax H3 V2V Temporal Window & Spatial Tiles OLD**. It is unchanged, so **saved workflows keep their settings and render exactly as before**. For new workflows, use the new node.
- The `carry_overlap` switch is gone from the new node (carrying is always on); `overlap_frames` only appears with `carry_mode` = `carry_frames`.
- The example workflows now use the new node.

**1.4.0** — new node: **Minimax H3 Multi Guide**
- All your guide frames in one node instead of a chain of Add Guide nodes: connect an image (or a clip) to `guide_0` and the next guide slot appears, each with its own `frame_idx`; audio guides work the same way (`audio_0`, `audio_frame_idx_0`...). See [Multi Guide node](#multi-guide-node).
- New tip on writing prompts for tiles (sentences that are true in any crop of the frame).

**1.3.1** — the registry's 1.3.0 was published from an unfinished test build (with separate `style_anchor` / `tile_sync` switches). 1.3.1 is the real 1.3.0: `sync` is an option of `tile_carry`. If you saved a workflow with 1.3.0, re-add the V2V node.

**1.3.0** — tiles no longer ghost on fast motion (1.2.0 workflows load fine, no settings moved)
- New `tile_carry` option **`sync`** (now the default for new nodes): all tiles take every sampling step together, and their overlaps are averaged after each step. Neighbouring tiles have to agree on where things are, so a fast-moving subject crossing a seam no longer comes out doubled (ghost heads, double eyes), and every tile keeps following the input's motion. Same VRAM (the model still sees one tile at a time) and about the same time. Works with or without temporal windows.
- Saved workflows keep their old `tile_carry` value (`own_tile` / `blended`), so they render exactly as before. Switch them to `sync` to get the fix.
- New `example_workflows` folder (see [Example workflows](#example-workflows)).

**1.2.0** — ⚠️ the V2V node's settings were reordered, so **old workflows load with shifted values**
- New `carry_frames` (right under `carry_overlap`): how many of the overlap frames the next window gets as its guide. Fewer = less extra memory from window 2 on, while the whole overlap is still crossfaded. At or above `overlap_frames` (the default with overlap 22) it carries the whole overlap, exactly as before.
- Settings regrouped: `overlap_frames` sits under `temporal_windows`, `carry_frames` under `carry_overlap`, and `tile_mode` right under `spatial_tiles`, followed by its tile settings.
- **If an old workflow looks wrong after updating:** delete the V2V node and add it again, then re-enter your settings. To see what your old settings were, switch the pack back to **1.1.4** in ComfyUI Manager (Custom Nodes Manager → this pack → *Switch Ver* → 1.1.4), restart, open the workflow and note the values, then update to 1.2.0 again and enter them in the new node. The Long Generation node is unchanged.

**1.1.4**
- The V2V node now only shows the tile settings of the chosen `tile_mode`: `tile_width` / `tile_height` for `tile_size`, `tiles_across` / `tiles_down` for `tile_count`. The others are hidden, not removed, so saved workflows keep all their values.

**1.1.3**
- New `tile_mode` for the V2V node: `tile_size` (as before: set `tile_width` / `tile_height` in pixels) or `tile_count` (set `tiles_across` × `tiles_down`; the tile size follows from the frame size). Both use `tile_overlap`. The new settings are at the bottom of the node, so saved workflows keep their values.

**1.1.2**
- Much faster start with tiles + `plate`: all plate pieces are now encoded first (video VAE), then all prompts (text encoder). Before, the two big models were swapped onto the GPU once per window × tile, which on long, tiled shots could take a very long time before the first sampling step.
- Progress before sampling: the console shows `encoding plate piece 3/12 …` / `encoding prompt 5/12 …`, and the node's progress bar moves, so a long start no longer looks stuck.

**1.1.1**
- Long Generation: every action that falls inside a window is listed in that window's timeline again, even one that starts near the window's end. Holding those back (1.1.0) made the next window jump to the new action, which caused more cuts; listing them lets H3 set the action up inside the same shot. Actions may start a little earlier than scheduled — space your timeline a bit more if they do.

**1.1.0**
- New node: **Minimax H3 Long Generation (mo-akkakk)** for long text-to-video, image-to-video and first/last-frame generation. Windows are sampled one after another, each continuing from the previous one's finished frames, and an optional `prompt_schedule` (or a `Timeline:` in your prompt) gives every window the scene plus its own part of the story, re-timed in H3's native timeline format. See [Long Generation node](#long-generation-node-text--image-to-video).
- The V2V node is unchanged.

**1.0.9**
- The node is renamed *Minimax H3 V2V Temporal Window & Spatial Tiles*, to make clear it follows a reference video (V2V). Saved workflows keep working: only the displayed name changed.
- Clearer console message: without a reference video, the node now says every window uses the same prompt (which is expected), instead of warning that CLIP is not routed.

**1.0.8**
- **Exact tile crops (automatic).** When the plate is smaller than the output (always in stage 2, and in stage 1 above about 1 MP), each tile now gets exactly its own area of the plate. Before, the crop was rounded out to a coarse grid, so each tile followed a slightly zoomed or shifted plate and neighbouring tiles disagreed (shifting, doubling or changing content at tile overlaps). When plate and output are the same size, nothing changes.
- **New optional `plate` + `vae` inputs.** Reference to Video always shrinks reference videos to about 768p. Connect your full-resolution video to `plate` and each tile's plate piece is cut from it at full detail instead. See [The plate input](#the-plate-input-optional).
- **New `plate_scale` setting** to trade the plate's detail for speed.

**1.0.7**
- New `tile_carry` setting (default `own_tile`): with tiles and `carry_overlap`, each tile now continues from its own unblended frames of the previous window instead of the blended picture. Blending differences are no longer fed forward from window to window, so long tiled shots no longer slowly drift away from the plate. `blended` keeps the 1.0.6 behaviour.

**1.0.6**
- Spatial tiles are back to the 1.0.3 method: every tile is sampled on its own crop and the tiles are feather-blended. The 1.0.4 frozen-overlap tiles stitched badly in real use, in stage 1 and stage 2, and have been removed.
- `tile_audio`: `generate_once` now simply uses the first tile's soundtrack (no masks), instead of averaging one soundtrack per tile as 1.0.3 did. `keep_input` outputs the incoming audio untouched.
- `color_match` for tiles now compares each tile with the tiles already blended into its overlap.
- Kept from 1.0.4/1.0.5: guide clips crossing a window edge are cropped instead of dropped, guide latents are resized to the frame, the device fix.

**1.0.5**
- Fix: with spatial tiles on, 1.0.4 could stop with "Expected all tensors to be on the same device (cuda:0 and cpu)". The tile mask is now built on the GPU.

**1.0.4**
- Tiles now run one after another. Each tile is prefilled with its finished neighbours over the overlap: the outer half of that band is frozen and the inner half is blended in, so seams continue the neighbour instead of being averaged.
- New `tile_audio` setting. `generate_once` (default): the first tile makes the soundtrack and the other tiles keep it, instead of averaging one soundtrack per tile. `keep_input`: the incoming audio is kept untouched (stage 2).
- A guide clip that crosses a window edge is no longer dropped: the window keeps the 17-frame chunks inside it, plus the clip's audio.
- Guide latents at another resolution are resized to the frame before tiles crop them.
- New `color_match` switch (off by default): removes a small colour/brightness offset between tiles and between windows.
- Saved workflows keep their settings; the two new widgets are added at the end.

**1.0.3**
- New `short_final_window` switch (off by default): the last window can keep its natural shorter length instead of being pulled back to a full window.
- New `min_final_window_frames` (default 22): the shortest the last window may be when `short_final_window` is on.

**1.0.2**
- README and tooltips: spatial tiles also work in stage 1 when a plate (reference video) drives the shot.
- Removed the note that the plate must be 24 fps; testing showed it doesn't matter.

**1.0.1**
- New `temporal_windows` switch: turn windows off to run the whole length as one native pass (tiles still available).

**1.0.0**
- First release: sequential temporal windows with overlap carry and crossfade, per-window (and per-tile) prompt re-encoding, spatial tiles, works with KSampler and SamplerCustomAdvanced.

</details>

</details>

<details>
<summary><h2>Install</h2></summary>

**ComfyUI Manager / Registry:** search for *Minimax H3 V2V Temporal Window & Spatial Tiles* (published as `comfyui-minimax-h3-temporal-window-spatial-tiles`; before 1.0.9 it was called *Minimax H3 Temporal Window & Spatial Tiles*).

**Manual:**
```
cd ComfyUI/custom_nodes
git clone https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles
```
Restart ComfyUI. It needs ComfyUI with native MiniMax H3 support (v0.35.0 or newer) and has no extra dependencies.

</details>

<details>
<summary><h2>Example workflows</h2></summary>

In the `example_workflows` folder (also listed in ComfyUI under **Workflow → Browse Templates**, in this pack's section):

| Workflow | What it does |
|---|---|
| `Minimax-H3_Video_Editing_1STG.json` | Stage 1: video editing / restyling with Reference to Video, run through the V2V node, with guides from the Multi Guide node. |
| `Minimax-H3_Video_Editing_1STG_2Batchs.json` | The same stage-1 editing, with the shot processed in two batches (Batch 01 and Batch 02), each with its own inputs, conditioning and sampling. |
| `Minimax-H3_Video_Editing_Ripple.json` | Edit propagation with the [H3 Ripple LoRA](https://huggingface.co/WepeNerd/H3_Ripple/tree/main): the source video goes in as a guide first, then the edited reference images. Keep the workflow's prompt; only add to it if the result drifts from the intended style. |
| `MiniMax_H3_Inpainting_1STG.json` | Stage 1 inpainting: only a masked area of the video is regenerated. |
| `MiniMax_H3_Inpainting_cropping_1STG.json` | Stage 1 inpainting on a crop: the masked area is cropped out and generated on its own, then placed back into the video. |
| `Minimax-H3_latent_upscaler.json` | Stage 2: latent upscale of the stage-1 result, then a refine pass through the V2V node. |
| `Minimax-H3 R2V + De-Smear.json` | Reference to Video with the new Long Generation node (`window_mode` on Auto) and a prompt with a timed line for each action. Two optional clean-up passes for smeared motion are included, bypassed: **De-Smear Final Result** and **De-Rope** (try De-Smear first). Multi Guide is bypassed too: enable what you want to use. The prompt enhancer is bypassed as well: when on, it rewrites your prompt before the video is made and needs `qwen3vl_8b_int8_convrot.safetensors`. |
| `Minimax-H3 Video Regenerate_Extend + De-Smear.json` | Regenerates parts of a video or makes it longer with the [Video Regenerate/Extend node](#video-regenerateextend-node), with a reference picture. Long Generation, the prompt enhancer, Multi Guide and the De-Smear and De-Rope passes are included but bypassed. |

They use a few other node packs; ComfyUI Manager's **Install Missing Custom Nodes** finds them: KJNodes, Video Helper Suite, rgthree, Easy Use, RES4LYF, Nuke Nodes, MTB (comfy-mtb), MaskVidExperiments, ComfyUI-Open-H3-Regenerate, Comfyui_DualVideoCompare, ReservedVRAM and fearnworks nodes. The two De-Smear workflows also use ComfyMath, [Minimax-H3-Temporal-Latent-Upscaler](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler) (De-Smear) and [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) (De-Rope); if the Manager does not find the last two, install them from these links. The De-Smear model comes from [BobMcoy/MinimaxH3_Temporal_Upscaler4x](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x/tree/main) and goes in `ComfyUI/models/h3_temporal_models`. The latent upscaler model comes from [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) (a note in the workflow links it).

</details>

<details>
<summary><h2>V2V Temporal Window &amp; Spatial Tiles node</h2></summary>

### Wiring

```
UNETLoader -> (shift / LoRA / low-VRAM patches) -> Minimax H3 V2V Temporal Window & Spatial Tiles -> BasicGuider or KSampler
CLIPLoader ------------------------------------> (clip in ... clip out) -> MiniMax H3 Reference to Video
Your video at output resolution (optional) ----> plate
VAE (optional, with plate) --------------------> vae
```

Everything else is the stock H3 workflow: Reference to Video (with your video as `ref_video_0`), Add Guide, SamplerCustomAdvanced or KSampler, and VAE Decode.

**Always route the CLIP through the node.** It records what Reference to Video encodes and re-encodes the prompt for every window and tile. Qwen then sees only that window's frames of `<Video 1>` (with timestamps from 0), cropped to that tile — exactly like a manually cut batch. Without this, every window reads a description of the whole shot and timing drifts.

- **Stage 1:** full sigmas.
- **Stage 2:** decode → upscale → VAE Encode → Concat AV Latent (with the stage-1 audio), or upscale the latent directly with [LBH-123-AI's MiniMax H3 latent upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler). Then use a second copy of the node, usually with `spatial_tiles` on, and sample with low sigmas (see Tips).

### Writing the prompt

**This node has no timeline: every window reads the whole prompt and is given every reference picture.** So write only what is true for the whole video: what `<Video 1>` is, what to take from it, and how things look. Let the video do the timing. If something must appear only later in the shot, or sounds and speech need their own time, use [Long Generation](#following-a-reference-video) with the same reference video instead.

### Settings

The settings below are the new node's, in the order it shows them. The OLD node has the same settings in its 1.4.0 order, plus `carry_overlap` and always the `carry_frames` method.

#### Temporal windows

| Setting | What it does |
|---|---|
| `temporal_windows` | On: the shot is split into windows. Off: the whole length runs as one native pass (tiles still work). |
| `window_frames` | Frames per window, including the carried frames, on H3's 17k+5 grid (124 = 5.2 s, 175 = 7.3 s). Keep it within what H3 handles accurately on your setup. |
| `short_final_window` | Off (default): the last window is pulled back to a full `window_frames`, re-generating some frames at the end. On: the last window keeps its natural shorter length, saving time. |
| `min_final_window_frames` | With `short_final_window` on: the shortest the last window may be (5, 22, 39, 56…). |
| `carry_mode` | How each window continues from the previous one. **`prefix`** (default): the previous window's last `carry_prefix_frames` frames are put into the start of the next window as frozen frames (video and audio). They are kept exactly, not generated again, so the join is exact, nothing is crossfaded, and no extra tokens are added. **`carry_frames`**: the 1.4.0 method: windows share `overlap_frames`, the next window regenerates them guided by the previous window's last `carry_prefix_frames` frames (extra tokens), and the two versions are crossfaded. |
| `carry_prefix_frames` | `prefix`: how many frozen frames start each window after the first (5, 22, 39…); must be less than `window_frames`. 22 is a good default; more gives the next window more motion to continue from. `carry_frames`: how many of the overlap frames guide the next window (at or above `overlap_frames` = the whole overlap). |
| `overlap_frames` | Only with `carry_mode` = `carry_frames`: frames shared by neighbouring windows (5, 22, 39…), regenerated and crossfaded. |

#### Spatial tiles

| Setting | What it does |
|---|---|
| `spatial_tiles` | On: each window is split into overlapping tiles. Needs a plate (a reference video): without one, a full-denoise pass in tiles repeats the subject in every tile. |
| `plate_scale` | Only with the `plate` input connected: see [The plate input](#the-plate-input-optional). |
| `tile_mode` | `tile_size` (default): tiles are `tile_width` × `tile_height` pixels, and as many as needed are used. `tile_count`: the frame is split into `tiles_across` × `tiles_down` tiles, and their size follows from the frame size and `tile_overlap` (the console prints the resulting tile size). |
| `tile_width` / `tile_height` | With `tile_size`: tile size in pixels. Use a size H3 handles well on your setup (for example 960 × 544, or about 1 MP). |
| `tiles_across` / `tiles_down` | With `tile_count`: how many tiles horizontally and vertically (1 = no split in that direction). Handy when the output size changes between shots. Keep the resulting tiles at a size H3 handles well. |
| `tile_overlap` | Pixels shared by neighbouring tiles, which are feather-blended there. Used by both tile modes. Use 192 px or more. |
| `crop_ref_images_per_tile` | Also crop `<Picture N>` reference images to each tile. On when the picture is a frame of the shot (e.g. an edited first frame); off for character, product or style references. |
| `tile_audio` | `generate_once` (default): use the soundtrack generated by the first tile. `keep_input`: keep the incoming audio untouched — use it in stage 2 when the stage-1 audio is final. |
| `tile_carry` | How tiles are sampled and continued. `sync` (default, recommended): all tiles step together and their overlaps are averaged after every step, so tiles agree (no ghosting on fast motion); each window continues from that agreed picture; the per-tile `color_match` is skipped (not needed). `own_tile`: each tile is sampled on its own, blended at the end, and continues from its own frames of the previous window (1.2.0 default). `blended`: like `own_tile` but continues from the blended picture (1.0.6 and earlier). |
| `color_match` | Off by default. Removes a small colour/brightness step between a tile and its neighbours, and between a window and the previous one. Try it only if you see a tone step at seams. |
| `skip_tail` | Off by default. Drops the last 17 frames of each window (not the last window) before the next one carries on: H3's final frames are slightly softer and its motion winds down there. The next window starts 17 frames earlier and makes them again. About 10% more time on long videos. |

#### The plate input (optional)

| Input / setting | What it does |
|---|---|
| `plate` | Your video at full resolution. Only used with `spatial_tiles` on. |
| `vae` | The video VAE, needed with `plate`. |
| `plate_scale` | Size of each tile's plate piece, relative to the tile. `1.0` = full detail (slowest). `0.5` = a quarter of the reference tokens: much faster, still exactly aligned and sharper than no plate. |

**Why use it.** Reference to Video always shrinks a reference video to about 768p, whatever size you generate. When you generate above about 1 MP, or refine in stage 2, every tile then follows a small, soft piece of that copy. With `plate` connected, each tile's piece is cut from your full-resolution video instead, so tiles follow real detail and stay locked to the original.

**How to feed it:**
- Keep your video connected to Reference to Video as `ref_video_0` as well — the node needs it for the prompt and timing, and only swaps in the sharper pieces. That copy can be small (e.g. 1 MP), since it is shrunk to 768p anyway.
- `plate` must be **the same clip**: same first frame, same frames, at least as long — just at higher resolution.
- Feed it at about **your output resolution**. A 4K plate works but takes a lot of RAM (about 100 MB per frame).

**Cost.** Before the first sampling step, the node encodes every window × tile once: first all plate pieces, then all prompts (the console shows the progress). With many tiles and windows this takes a while. Each tile's plate piece is encoded once with the VAE before sampling, and bigger plate pieces mean more reference tokens at every sampling step. At `plate_scale` 1.0, expect a run to take about 1.6× as long as without the plate (in testing: 1330 s vs 812 s); lower `plate_scale` to get most of that time back.

### Tips

- **Prompts for tiles: write sentences that are true in any crop of the frame.** Every tile reads the same prompt, so a tile that only shows an empty passenger seat, told to "match the head movement of the man", adds a man. Say "every person in `<Video 1>`" instead of "the man", add explicit lines like "only the people visible in `<Video 1>` appear, nobody is added, empty seats stay empty" (at cfg 1 there is no negative prompt, so the "no" goes in the positive), and use H3's own reference names `<Video 1>` / `<Picture 1>` (counted from 1), not `<ref_video_0>`. Example (car on a green screen):
  > `<Video 1>` is the source footage. Keep its camera motion exactly, and keep every person in it exactly as they are: the same head movement and micro expressions, matched to the pixel. `<Picture 1>` is the final look of the shot. Outside the car windows the green screen is replaced by a cliff road matching `<Picture 1>`; the car is already moving along it, with no car shake. Inside the car everything stays as in `<Video 1>`: only the people visible in `<Video 1>` appear, nobody is added, and empty seats stay empty. Nobody talks, mouths stay still. Sound: ambient road noise, no speech.
- **Write the prompt so it is true for every frame**, because each window reads it on its own.
- **This node is for video-to-video.** Windows follow the reference video, which tells each window where it is in the shot. With only text or a picture (no `ref_video_0`), every window gets the same prompt, so each window tends to act out the whole prompt again — a long story "restarts" every window. For text- or image-driven generation, use the **Long Generation** node instead.
- **Use H3's reference tags in the prompt:** `<Video 1>`, `<Picture 1>`, `<Audio 1>` (counting from 1 for each kind). These are the labels Qwen actually sees; input names like `ref_video_0` are not.
- **Avoid thin padding bars.** H3 works on 16 × 16-pixel blocks. If you pad a plate to round its size and the bars are thinner than about 16 px, H3 partly paints over them and the picture comes out slightly squashed and shifted. Use edge padding (repeat the last pixel), bars of 32 px or more, or crop instead of padding.
- **Stage 2: check your real sigmas.** `BasicScheduler` with `denoise` does not start at that amount of noise: with `linear_quadratic`, denoise 0.4 actually starts at sigma 0.93, almost a full re-generation, and windows and tiles will then disagree. For a refine, start around 0.2–0.45 (e.g. with ManualSigmas).
- **Seam where windows join:** use `carry_mode` = `prefix` (exact join). With `carry_frames`, increase `overlap_frames` (22 → 39). With `prefix`, if the motion changes character right after the frozen frames, try a longer `carry_prefix_frames` (22 → 39).
- **Seam between tiles:** increase `tile_overlap`, then try `color_match`.
- **Out of memory at window 2 (often on big cloud GPUs, e.g. "exceeds allowed memory" right after window 1).** From window 2 on, each window also holds the carried frames, so it is a bit bigger than window 1, and ComfyUI's built-in model compiler (the console shows `Comfy model compiler graph breaks`, part of dynamic VRAM) re-records for the new size. This is ComfyUI itself, not a torch compile node in the workflow. Fixes, in order: start ComfyUI with `--disable-comfy-compiler`; if it still fails, add `--disable-dynamic-vram`; then lower `carry_frames` (or `overlap_frames`) or `window_frames`. With the new node's `prefix` mode this does not happen: a prefix adds no tokens, so every window has the same size.
- **Fine texture flickering ("micro-boiling") at high resolution** comes mostly from the model and sampler (few-step LoRAs especially), not from tiling. Generating at about 1 MP and refining in stage 2 at low denoise is the most stable route to high resolution.

### How it works

The node registers an `OUTER_SAMPLE` wrapper on the model, so it works with any guider and sampler. For each window:

1. It slices the noise and latent to the window, and the audio to the matching span on H3's 40 Hz audio grid.
2. It re-times the native conditioning to the window: reference-video latents are sliced, guide frames are moved to window time (a guide clip crossing the window edge keeps its 17-frame chunks inside the window).
3. It continues from the previous window: with `prefix`, the previous window's last frames (and audio) are written into the start of this window's latent with a denoise mask of 0, so H3 treats them as clean, finished frames and keeps them; with `carry_frames`, they are appended as a guide clip and the window regenerates its overlap.
4. It swaps in the per-window prompt encoding.
5. With tiles, it runs each tile on its own crop of everything above — noise, latent, plate, guides and prompt — and feather-blends the tiles.
6. It writes the window into the output (with `carry_frames`, the regenerated overlap is crossfaded; with `prefix`, the frozen frames are already identical).

Windows start on H3's 17-frame VAE-clip boundaries, so every window and every carried overlap is a valid H3 length.

### Limits

- Tiles are sampled independently and blended afterwards, so very flat areas (sky, walls) can show slight differences between tiles. A wider `tile_overlap` helps, and `color_match` can help with tone steps.
- Everything outside the plate (new content your prompt adds) is invented separately per tile and window, so keep the prompt consistent and the overlaps generous.

</details>

<details>
<summary><h2>Long Generation node (text / image to video)</h2></summary>

**Minimax H3 Long Generation (mo-akkakk)** makes long videos from text, a first frame, first and last frames, or reference pictures. It needs no reference video, but it can [follow one](#following-a-reference-video). Like the V2V node, it samples overlapping windows one after another, and each window continues from the previous window's finished frames, so the picture stays sharp and the character stays the same. What it adds is a **timeline**: each window is told only its own part of the story, so the story moves on instead of restarting every window.

### Wiring

```
UNETLoader -> (shift / LoRA / low-VRAM patches) -> Minimax H3 Long Generation -> BasicGuider or KSampler
CLIPLoader ----------------------------------> (clip in ... clip out) -> MiniMax H3 Image to Video (or Reference to Video)
```

Route the CLIP through the node — that is how it rewrites each window's prompt. Set the length on Image to Video (e.g. 294 frames = 12.25 s at 24 fps).

Put LoRAs before the node, and load each one only once in the whole chain.

### Writing the prompt

**Want an AI to write it for you?** Give the [prompting skill](skills/h3-long-generation-prompting/SKILL.md) to Claude, ChatGPT or another assistant.

A prompt has two parts:

1. **The scene** — in the conditioning node's prompt box (Image to Video or Reference to Video). Everything that is true for the whole video: the look, the character, the places, the camera, the audio. Every window gets it unchanged.
2. **The timeline** — the actions, each with its time. You can write it in either of two places; both give exactly the same result:
   - **in the node's `prompt_schedule`** (shown below), or
   - **in the same prompt box as the scene, with `prompt_schedule` left empty** — see [Timeline in the prompt box](#timeline-in-the-prompt-box-no-prompt_schedule).

**Scene** (Image to Video prompt):
```
A cinematic medium shot of a young man with short dark hair, round glasses and a brown wool coat on a quiet snowy city street at dusk, past small shops. Just ahead on his right is a small bakery with a warmly lit window full of cakes and a wooden door. Warm shop lights, light falling snow, handheld camera in front of him. No text on signs.
```

**Timeline** (`prompt_schedule`):
```
0s: he walks slowly along the street toward the camera
3s: he slows down and stops in front of the bakery window
6s: he smiles and points at a cake behind the glass
9s: he pushes open the bakery door and steps inside
```

Each window then gets the scene plus its part of the timeline, re-timed so the window starts at 0 s — the way MiniMax's own templates write prompts:
- **An action without speech** goes to every window it runs through, also for the carried frames, so each window knows what is in the shot and what is still happening.
- **A line with speech** (`<d>`, quotes, or words like "says" or "whispers") goes only to the window it starts in, so it is not said a second time. These words count anywhere, also in "the wind whispers" or "he says nothing": for a silent line write "the wind blows" or "nobody speaks".

For example, with the length set to 294 frames (12.25 s) and the default settings (`window_mode` Auto, `max_window_frames` 124, `carry_prefix_frames` 39), the timeline above makes four windows, one per line:

| Window | New part it makes | Timeline it is told (its own time starts at 0 s) |
|---|---|---|
| 1 | 0–3 s | `[0s-3s] he walks slowly…` |
| 2 | 3–5.9 s | `[0s-1.6s] he walks slowly…`, `[1.6s-4.5s] he slows down and stops…` |
| 3 | 5.9–8.7 s | `[0s-1.6s] he slows down and stops…`, `[1.6s-4.5s] he smiles and points…` |
| 4 | 8.7–12.25 s | `[0s-1.6s] he smiles and points…`, `[1.6s-5.2s] he pushes open the bakery door…` |

The first 1.6 s of windows 2 to 4 are the 39 frames carried in from the window before. They are already finished; their line is only repeated so that H3 knows what is in the shot. So window 3 gets:
```
<the scene>

Timeline:
[0s-1.6s] he slows down and stops in front of the bakery window
[1.6s-4.5s] he smiles and points at a cake behind the glass

One continuous shot, no cuts.
```
**Keep each line short enough for one window.** A longer line is split, and its second window is only told that the same shot goes on, so the action can stall or start again. With 39 carried frames, use at least:

| Longest line | `max_window_frames` |
|---|---|
| 3 s | 124 (default) |
| 4 s | 158 |
| 5 s | 175 |
| 6 s | 192 |

Longer windows need more VRAM. If they do not fit, write shorter lines.

With `window_mode` on **Manual**, windows have a fixed length and do not follow your lines, so one window can hold the end of one action and the start of the next.

A quick action written as a long line ("he opens the door" for 6 s) can happen twice: end its line when the action ends, and add a line for what comes after. A window with no line gets the scene alone and simply continues what the carried frames show. The console prints every window's prompt, so you can check what each one received.

### Prompting rules

**What goes where**
- **The scene is told to every window, so it must be true from the first frame to the last.** Put the look, the light, the place, the sound and anyone who is there the whole time in it. Do not put actions, camera moves or "the first frame" in it: every window would start them again.
- **Someone or something that appears later belongs only in the timeline**, from the line where it appears. If the scene describes the monster, the first window already draws it. Name its reference picture in that line too: `the creature from <Picture 2> steps into the light`.
- **A place or object that is there all along belongs in the scene**, even if it is only used later (the bakery, the door). If an action needs something the scene never mentions, H3 tends to cut to it.
- **Before it appears, describe what is there** ("the street ahead is empty"), and do not mention what is still to come.
- **Only name what may be seen.** "Filmed on a phone" or "his trembling hands" can put a phone or hands in the picture. Write what it looks like instead: "shaky, grainy, low-quality night footage".

**Writing the lines**
- **One action per line, in the order they happen.** Avoid "he runs, then turns round" in one line: with Auto, the next window is told the previous silent line again for its carried frames, and an action in it can be done a second time after the join. Give the turn its own line, starting at the turn.
- **Write what is new, and say where things are now.** After "the foot slams down", the next line is "the foot is already on the ground; the titan slowly kneels", not the landing again.
- **Say how often:** "turns round once", "never backs away".
- **Keep an action that must not be interrupted in one line, and in one window.** For a turn that reveals a monster which then attacks, write one line, and set `max_window_frames` high enough to hold it: its length in frames plus the carried frames. The console lists the windows.
- **Quick camera turns can start 0.5 to 0.8 s late** when they come right after a window join. Allow for it in the timing.
- **Keep some of the place in the frame at a join.** After a close-up that hides it, H3 may go back to the view in your location picture.
- **Give each action a few seconds.** H3 sees the next action coming and may start it a little early. If it does, space the times further apart.
- **Dialogue:** one short sentence per line, with a line after it for what he does while silent (`9s: he keeps walking silently`). A spoken line is given to one window only, the one that starts it, so keep each sentence shorter than a window's new frames (the window length minus the prefix: 85 frames = 3.5 s with the defaults), or use longer windows.
- **Cover the whole length**, so no part of the video is left without a line.

**Reference pictures (Reference to Video)**
- **Say what each picture is:** `<Picture 1> is the alley, <Picture 2> is the monster, shown in a character sheet`. If it must stay out of the first windows, leave its picture out of the scene and introduce it in its own line.
- **Every window is given every picture** (except with `hard_cuts`), but each window is only told its own lines. In our renders a monster whose sheet was connected from the start stayed out until its line.
- **A picture of the place also pulls the camera to its angle.** If the camera later looks the other way, connect a picture of that side as well and name it in that line: `he looks back at the lamps, seen from the other side as in <Picture 3>`. A mirrored copy of the first picture can be enough.
- For a soundtrack that must play in time across the video, add it with Add Guide (audio) at frame 0 instead of as reference audio.

**A complete example** (Reference to Video prompt box, `prompt_schedule` empty, 328 frames, Auto, `max_window_frames` 141 so that the last line stays in one window):
```
<Picture 1> is the location: a narrow dark brick alley at dusk.
One continuous first-person view of a frightened man standing in the alley from <Picture 1>, at eye level, always looking toward the street at its far end. Raw, dark, grainy handheld footage, cold blue light. The sound is close: his fast breathing, a low rumble, rattling metal.

Timeline:
[0s-3.1s] The street at the end of the alley is empty. A distant deep boom; the ground jolts once and dust drifts down.
[3.1s-5.2s] The street is still empty. A louder boom shakes the view and small debris jumps on the ground.
[5.2s-7.3s] A colossal foot of the monster from <Picture 2>, a character sheet, comes down onto the street and lands once. Dust rolls toward the view.
[7.3s-9.5s] The foot is already on the ground. Behind it the monster's enormous body lowers slowly, and loose bricks fall from the roofs.
[9.5s-13.7s] The monster's face comes down into the opening at the end of the alley and moves slowly closer until it fills the space between the walls. The man's breathing stops.
```

### Following a reference video

With Reference to Video you can connect a reference video too, such as a rough 3D animation of the shot (a previs). Each window is then given its own part of the video plus its own lines, so the video sets the camera and the timing, and the timeline says what things are and what can be heard.
- **Say what the video is for:** `<Video 1> is a rough grey 3D animation of the whole shot. Follow its camera, timing and movement exactly, but never its look: every smooth grey shape becomes a real photographed thing.`
- **Make the lines match the video**, with a line for each beat at the time it happens there.
- **Use this node, not V2V, when the shot tells a story.** The V2V node has no timeline: every window reads the whole prompt, so a monster that appears at 10 s can show up in the first window.
- H3 follows the movement closely but not to the frame, and quick turns can come a little late.

### When something goes wrong

The console prints the prompt of every window. Look there first: what a window did wrong is usually in what it was told.

| What you see | What to change |
|---|---|
| Something shows up too early | Take it out of the scene text; describe it only in the line where it appears. |
| An action or turn happens twice | It is in a line that runs into a window join, or in a line with two actions. Give it its own line, or raise `max_window_frames` so the whole line fits in one window. |
| The view jumps back to the opening | Take camera moves and "the first frame" out of the scene, keep some of the place in the frame, and say where the camera is now. |
| Looking the other way shows the same view again | Connect a picture of the other side and name it in that line. |
| H3 cuts to something else | Put the place or object in the scene, and make the action smaller. |
| Mumbled speech, or an improvised moment | A part of the video has no line. Add one for what happens there. |
| Only the ending is wrong | Keep the good part with [Extend Video](#extend-video-node) or [Video Regenerate/Extend](#video-regenerateextend-node) and make only the rest again. |

### Timeline in the prompt box (no prompt_schedule)

You do not need `prompt_schedule` at all. Leave it empty and write the whole prompt — scene and timeline — in the Reference to Video (or Image to Video / first-last) prompt box, with every timed line as a `[start-end]` range. The node finds those lines, splits them across the windows and re-times them exactly as it does a schedule (each window gets the scene plus its own lines):
```
<Picture 1> is the man, shown in a character sheet. <Picture 2> is the environment he walks through.
A cinematic full-body shot of the man from <Picture 1> walking slowly toward the camera through <Picture 2>. He holds a wooden pipe.

[0s-3s] he walks silently toward the camera and draws on the pipe
[3.5s-7.5s] he says in a deep, calm voice: "A man in a hurry walks past most of his own life."
[7.5s-10s] he walks on silently
```
- Only `[start-end]` lines are timeline lines here. The short form `5s: text` works in `prompt_schedule` only — in the prompt box it is read as ordinary scene text. A `Timeline:` heading is optional.
- The CLIP must still be routed through the Long Generation node (that is how it rewrites each window's prompt). Without it, every window gets the whole prompt with all its times.
- If both are filled in, `prompt_schedule` wins and the timed lines in the prompt box are ignored.
- **Cover the whole length.** End the last line at the end of the video (or set the length to where your timeline ends): a stretch with no line has no instruction, and with dialogue in the shot the model tends to fill it with mumbled speech.

### Automatic timing

You can leave the times out. Write one action per line, under a `Timeline:` heading at the end of the prompt box, or in `prompt_schedule`:
```
A dark alley at night, cinematic, handheld camera.

Timeline:
he walks down the alley
the giant foot slams down
the titan slowly kneels
```
- **The video's length is divided between the lines.** A line with speech in `<d>` tags or quotes gets the time its words need (about 2.5 words a second, plus a second); the other lines share the rest equally. The console shows the times it chose, and says so when the video is too short for the lines.
- **Each line starts where a window can end**, so with `window_mode` on Auto every line gets its own window. After kept footage (Video Regenerate/Extend, Extend Video) only the part to make is divided.
- **It is all or nothing:** as soon as one line has a time, the timeline is read as before and nothing is timed for you.
- **In the prompt box, everything below `Timeline:` counts as an action**, one per line, so put the scene above it.
- It is an estimate: a quick action may get more time than it needs. Write the times yourself when they matter.
- Not in the OLD node, which reads lines without times in `prompt_schedule` as one long action.

### Auto windows

With **`window_mode`** on **Auto** (the default; `auto_windows` in the OLD node), the windows follow your timeline instead of a fixed length: each line gets a window of its own, as long as that line (plus the frames carried in). A short action gets a short window, and every action or sentence is made whole inside one window instead of being cut at a window join.
- **`max_window_frames` is the longest window** (`window_frames` in the OLD node). A line longer than that is split into windows of that length plus a shorter one for the rest. Only the first of them is told the line; the others are told that the same shot goes on and nobody speaks. A window is also told the silent action in its carried frames, so it knows what is already in the shot. For a spoken line it is better not to split it: the console says which `max_window_frames` keeps it whole (if your VRAM allows it).
- **Windows still carry on from each other** (prefix or carry_frames, skip_tail, keystone), exactly as with fixed windows.
- **Each window ends just before the next line starts**, on H3's grid (window lengths are 17k+5 frames), so a window may end up to 16 frames before its line ends. The next line then starts right there, so no frames are left without a line. When the grid falls just one frame after the next line's time, the window ends there instead (not in the OLD node).
- **A line under about 17 frames joins the next one** — a window that short would only add a join.
- More lines means more windows and more joins, where drift can creep in: give each line a real action rather than splitting one action into many lines.
- Works with `prompt_schedule` and with a timeline in the prompt box; with `hard_cuts`, inside each shot. The console lists the windows.
- **With no timeline at all**, Auto makes windows of `max_window_frames`, like Manual.

### Several shots (hard_cuts)

By default Long Generation makes **one continuous shot**: every window continues from the end of the previous one. Turning `continuous_shot` off only removes the "One continuous shot, no cuts." line from the prompts — the windows still carry on from each other, so a "cut" in the timeline tends to become the next character walking into the previous shot.

For a video made of several shots, turn on **`hard_cuts`** and start each new shot's line with `cut:`, `[Shot N]` or `hard cut`:
```
0s: [Shot 1] Full-body shot of <Picture 1> alone, waving to the right.
7s: [Shot 2] Hard cut to <Picture 2> alone, smiling and waving back.
11s: [Shot 3] Hard cut to a wide shot of <Picture 1> and <Picture 2> exchanging a high five.
```
- **A new window starts at each cut**, and nothing is carried across it: no frozen frames, no crossfade, no audio. The new shot starts fresh.
- **The cut snaps to the nearest 17-frame block** (a window can only start there): 7 s → frame 170 (7.08 s), 11 s → frame 272 (11.33 s). The console lists where each cut landed.
- **Each window is told only its own shot's lines.** The cut marker is removed, so the shot's first window gets `<Picture 2> alone, smiling and waving back` from 0 s — not "hard cut to", which would make it cut again inside itself.
- **Within a shot**, windows carry on as usual (prefix, skip_tail, keystone — the keystone is each shot's own first frame), so a long shot is still continuous. Keep `continuous_shot` on: each window is inside one shot.
- Lines without a marker continue the current shot. Works with `prompt_schedule` and with a timeline in the prompt box.
- **Each shot gets only the pictures it uses:** a picture named in a shot's lines goes to that shot only; a picture named only in the scene paragraph (e.g. `<Picture 4>` the room) goes to every shot. So name each shot's characters in its own lines, and keep the scene paragraph about the place: then a close-up of the father is not handed the mother's and the son's sheets, and they do not show up in it. In each shot's prompt the pictures are renumbered from `<Picture 1>` (the console shows the prompts), and scene sentences about pictures that shot does not get are left out.
- **Avoid a reference picture of the place in close-up scenes.** H3 tends to *show* every picture it is given: with a picture of an empty room in a shot, it often cuts away to that room inside the shot, even when told not to. Describe the place in words in the scene paragraph instead; in tight close-ups the background is soft anyway.
- **Say what each shot must not do.** H3 still decides the framing inside a shot. If it opens on a wide shot or adds a person in the foreground, write it out in that shot's line: "The shot opens directly on a tight close-up of … only, his face and shoulders fill the frame for the whole shot, nobody else in the frame." In the scene paragraph, "no other people are visible at any time, there is never a wide shot and the camera never cuts away from the person" helps.
- **Each shot can come out differently.** With one prompt for the whole scene, a shot you don't like means re-running all of them. For full control of every shot, one generation per shot, cut together in an editor, is still the most predictable way.

### Memory

A window only sees its prompt, your reference pictures and the frames carried in from the window before. Anything the video invented earlier (a pair of glasses, what is on the table) is gone once it is out of the carried frames. A longer `carry_prefix_frames` is a slow way to keep it: those frames are part of every window, so there are more and longer windows. Memory gives a later window just what it needs.

**`memory_frames`** (0 = off; try 1 to 3) gives each later window that many stills from earlier, as extra reference pictures after your own:
- **Which stills:** the opening frame first, then the first clean frame of each earlier line, newest first. Stills the window already carries are skipped, and so are stills of other people only: when a line names pictures (`<Picture 1>`) and this window's lines name only others, its still is left out. So a close-up of the son is not handed a close-up of the father.
- **Connect the video VAE to `vae`.** The text encoder then sees the stills too, as the next `<Picture N>`, and the node adds a sentence to the prompt saying what they are. Those windows are encoded right before they are made, so the text encoder and the model are loaded again for each of them. Without the VAE only the video model gets the stills: faster, but they weigh less.
- **Works with `hard_cuts`**, where nothing else is carried into a new shot.
- **If a still shows up as a shot of its own** (H3 can cut away to a reference picture), use fewer stills.

**`voice_memory`** gives someone who speaks again their own earlier voice as reference audio:
- Write speech as `<Subject 1> (S1) says, <d>[English] ...</d>`, with the same number for the same person every time.
- The voice comes from the first line of at least 2 seconds that the person speaks alone, and stays that one, so it does not drift. Someone who has not spoken yet gets nothing.
- A voice you connect yourself wins: say in the scene whose it is (`<Audio 1> is the voice of <Subject 1>.`).
- At most 3 voices and 15 seconds per window, yours included.
- H3 may now and then repeat words from a reference voice in a silent moment. Turn it off if you hear that.

Both are made for **Reference to Video** (the ref2va model). The console lists what each window remembers.

### Look lock

Every window continues from frames the model made itself, so a small shift in colour or brightness is handed on and grows from window to window. **`look_lock`** measures that shift after each window, against the first window of the shot (the only one made before any drift), and takes it off before the next window starts.
- **Best for one long shot with about the same framing**, from the third or fourth window on. It has nothing to do in a video with one window.
- **With `hard_cuts`** each shot is held to its own first window, so it only helps shots that are longer than one window. Nothing is matched across a cut.
- **It leaves a window alone** when the framing is different from the shot's first window (the camera moved on, or H3 cut to something else), when the light or colour changes a lot at once, and when the window holds a guide picture, a last image or a kept clip of yours. The console says for each window what was corrected, or why not.
- **Turn it off for a slow change of light you want**, such as a sunset: it cannot tell that from drift.
- It corrects colour and brightness only, not sharpness, faces or sound. `keystone` works on the same drift from the other side (it changes what the model looks at), and the two can be used together. Works with both `carry_mode`s.

### Settings

The **Long Generation OLD** node has the same settings in its old order, with an `auto_windows` switch in place of `window_mode`.

| Setting | What it does |
|---|---|
| `vae` (input) | The video VAE, only for `memory_frames`: lets the text encoder see the stills. |
| `prompt_schedule` | Optional. The timeline, one action per line: `5s: text` or `[5s-10s] text`. Empty = the `[start-end]` lines in the conditioning prompt are used as the timeline (see [Timeline in the prompt box](#timeline-in-the-prompt-box-no-prompt_schedule)); with none, every window uses the prompt as it is. |
| `window_mode` | **Auto** (default): windows follow the timeline, one window per line, as long as that line. **Manual**: every window has the same length. Only the chosen mode's settings are shown. See [Auto windows](#auto-windows). |
| `max_window_frames` | Auto only. The longest window (17k+5), including the carried frames; a longer line is split. 124 = 5.2 s. |
| `window_frames` | Manual only. Frames per window (17k+5), including the carried frames. 124 = 5.2 s. |
| `short_final_window` / `min_final_window_frames` | Manual only. As in the V2V node. |
| `carry_mode` | **`prefix`** (default): the previous window's last `carry_prefix_frames` start the next window as frozen frames (video and audio): kept exactly, not generated again, so the hand-off is exact and no extra tokens are added. **`carry_frames`**: the 1.5.0 method: windows share `overlap_frames`, the next window regenerates them guided by the previous window's last `carry_prefix_frames`, and the two versions are crossfaded. Either way every window continues from the previous one (there is no off switch: without it windows would be unrelated clips). |
| `carry_prefix_frames` | `prefix`: how many frozen frames start each window after the first (5, 22, 39…); must be less than the window length. Without a reference video these frames are all the next window has to continue the motion from, so 39 (the default) is recommended. `carry_frames`: how many of the overlap frames guide the next window (at or above `overlap_frames` = the whole overlap). |
| `overlap_frames` | Only shown with `carry_mode` = `carry_frames`: frames each window shares with the previous one (5, 22, 39…), regenerated and crossfaded. 39 recommended. |
| `continuous_shot` | On (default): adds "One continuous shot, no cuts." to every window's prompt, so H3 continues the carried frames instead of cutting when the action changes. Turn off if you want cuts. |
| `hard_cuts` | Off by default. For a video of several shots: timeline lines starting with `cut:`, `[Shot N]` or `hard cut` start a new shot, with a new window at the cut and nothing carried across it, and each shot gets only the reference pictures its lines name (plus those named only in the scene). See [Several shots](#several-shots-hard_cuts). |
| `memory_frames` | `0` = off. How many stills from earlier in the video each later window is given as reference pictures. See [Memory](#memory). |
| `voice_memory` | Off by default. Someone who speaks again in a later window is given their own earlier voice as reference audio. See [Memory](#memory). |
| `first_last_images` | For Image to Video. `own_window` (default): the first image is in the first window's prompt only, the last image in the last window's only — matching where they are used as frames. `all_windows`: every window's prompt shows both (can hold a look, but later windows may drift back toward the first frame). |
| `keystone` | Off by default; `carry_mode` = prefix. Against the slow drift of colour, light and sharpness over many windows: every later window is shown window 1's first frame (the only frame made before any drift) in place of its own first frame. The window's real frames are kept in the result; only what the model looks at changes. |
| `keystone_strength` | Only with `keystone` on. `normal` (default): one frame of window 1 is shown. `strong`: the opening of window 1 is shown in place of all carried frames except the last 8, which keep the motion going. It holds the look and sharpness more firmly, but movement, pose or lips can jump at a window join. Use it with `carry_prefix_frames` of 22 or more; with 5 it is the same as `normal` in most windows. |
| `keystone_step` | From which sampling step (0 = first) the keystone is shown. The steps before let each window set its own pose. `1` for 4–8 step LoRAs, about a quarter of the steps otherwise. |
| `skip_tail` | Off by default. Drops the last 17 frames of each window (not the last window) before the next one carries on: H3's final frames are slightly softer and its motion winds down there. The next window starts 17 frames earlier, carries the frames before them and makes those 17 again in its strong middle. About 10% more time on long videos. |
| `look_lock` | Off by default. Pulls each later window's colour and brightness back to the first window of its shot, against slow drift. Best for one long shot. See [Look lock](#look-lock). |
| `audio_fade_frames` | `0` = off; `carry_mode` = prefix. The last frames of the carried audio are partly regenerated, more toward the join, so the sound hands over smoothly. `7` (about 0.3 s) if you hear a pop or jump at window joins. |

There are no tiles in this node: without a reference video to follow, tiles would each draw the whole scene. For a high-resolution result, generate at about 1 MP here, then upscale and refine it with the V2V node, using your generated video as the plate.

### Limits

- When the action changes a lot, or needs a place that is not in the shot yet, H3 may still cut to a new camera angle. Describing every place in the scene and keeping actions small and continuous helps most.
- At each window join, motion can hesitate for a frame or two where the new window takes over. With `prefix`, if the motion changes character right after the frozen frames, try a longer `carry_prefix_frames` (39 → 56).
- ComfyUI's native **MiniMax H3 Context Windows** node is an alternative: it blends all windows at every step, which avoids hand-off moments but in our side-by-side test gave a noticeably softer picture and a character whose look slowly changed.

</details>

<details>
<summary><h2>Video Regenerate/Extend node</h2></summary>

**Minimax H3 Video Regenerate/Extend (mo-akkakk)** regenerates parts of your videos, or makes them longer, and keeps the rest. It freezes footage the same way as Extend Video, but you lay it out on a timeline instead of typing frame numbers.

```
MiniMax H3 Image to Video (or Reference to Video) --latent--> Minimax H3 Video Regenerate/Extend --latent--> KSampler / SamplerCustomAdvanced
Load Video --frames--> video_1,   --audio--> audio_1   (+ vae, audio_vae)
```

1. Connect up to 9 videos (24 fps) and their sound, then click **Open timeline editor**. Only the nodes your videos come from run (such as Load Video); the `latent`, the models and the rest of the workflow do not. If something is already running, it waits for it. While the videos are the same, it opens again at once.
2. Put the playhead where you want a cut and click **Split at playhead**. Select the part to redo and click **Regenerate this part**: it becomes an orange gap, which H3 fills with new picture and sound. Green parts are frozen.
3. Every video has its own track, as in editing software, the highest number on top. Where clips on two tracks overlap, the higher track is used; the covered part of the lower one is dimmed. **Add whole, at the white line** puts a video on its track once more.
4. Drag a clip to move it, or its edges to trim it. Click a gap to remove it. **First frame used** changes which footage a part shows without moving it, on any frame.
5. **Save**, then run the workflow. Every edit is stored in the node as you make it, so it is still there when you open the editor again, and it is saved with the workflow. **Reset** puts the whole input videos back, each on its track, one after another (Undo brings your cuts back). **Cancel** goes back to the timeline as it was when you opened the editor.

**Regenerate this part** takes the part out of every track. **Remove from this track** takes out only that clip, so a clip under it is used instead.

Keys: Space plays, S splits, Delete removes the selected clip from its track, Ctrl+Z undoes, the arrow keys step one frame (17 with Shift).

- **Snapping:** clips start on H3's 17-frame blocks and are 17k or 17k+5 frames long, so a cut goes to the nearest of those places. A clip that touches the next one is 17k; the last clip in the video is 17k+5.
- **Length:** the timeline sets the length of the video, so the length on Image to Video does not matter. Leave its `last_frame` empty (it would be placed by that other length). A reference video in Reference to Video is still cut to that length.
- **Total:** ComfyUI lists 124-362 frames (15 s) as H3's trained range; the editor tells you when the timeline is longer.
- **Gaps under 17 frames** between two clips get a warning: the model has very little room to join them.
- **Prompt:** describe the whole video, with the times of the timeline.
- **Faster with Long Generation or V2V:** windows that are completely frozen are skipped, but only when the kept part has its sound too. Connect the video's own audio, or ComfyUI's **Empty Audio** for silence, at least as long as the clip, with `audio_vae`. Without audio, H3 makes new sound there and those windows run.
- **With Long Generation:** the kept parts stay frozen in every window. Write the prompt as a timeline, with the times of the editor. Lines that lie mostly in the kept opening are left out; a line that starts there but lies mostly in the part to make starts where that part does, so the times need not match exactly. Without a timeline every window is told the whole prompt, so a spoken line is repeated. A gap that fits in one window joins best.
- Frozen parts go through the VAE once and come back very slightly softer, as with Extend Video.

</details>

<details>
<summary><h2>Extend Video node</h2></summary>

**Minimax H3 Extend Video (prefix) (mo-akkakk)** extends an existing clip — after it, before it, or on both sides. The clip (and its audio) is encoded into the latent as **frozen frames**: the noise mask is 0 there, so the sampler keeps them exactly as they are, and the rest of the video is generated around them, picture and sound. (A guide is different: guide frames are only shown to the model, and the frames at that spot are still generated.)

### Wiring

```
MiniMax H3 Image to Video (no first_frame) --latent--> Minimax H3 Extend Video --latent--> KSampler / SamplerCustomAdvanced
Load Video --frames--> video,   --audio--> audio  (+ vae, audio_vae)
```

- **Length:** set it on Image to Video (or Reference to Video) to the clip plus the extension, e.g. a 5 s clip + 10 s more = 365 frames. Leave Image to Video's first_frame empty.
- **`position` — where the clip goes:**

| position | Clip | Result |
|---|---|---|
| `start (extend after)` (default) | at the start | the rest is generated **after** the clip |
| `end (extend before)` | at the end | the rest is generated **before** it: a lead-in that arrives at your clip |
| `custom` | starts at `frame_idx` | new frames **before and after** it |

- **`frame_idx`** (shown with `custom` only): the frame where the clip starts. Clips start on H3's 17-frame blocks, so it steps 0, 17, 34, 51… (a value typed in between is rounded to the nearest one). If the clip would run past the end, the node stops and tells you the latest start that fits.
- **Lengths vs starts:** lengths are 17k+5 (5, 22, 39, 56…), starts are 17k (0, 17, 34…) — a clip is whole 17-frame blocks plus 5 frames. Image to Video already rounds the total length to 17k+5, so with a 17k+5 clip, `start` and `end` always fit exactly: e.g. a 56-frame clip in a 192-frame video at `end` is frames 136–191.
- **Frames used:** the model freezes whole latent frames (each one is 4 video frames, made from 17-frame blocks), so a clip is trimmed to the longest length that fills them: **17k** (whole blocks: 17, 34, 51…) or **17k+5** (5, 22, 39, 56…). A clip at the `end` must be 17k+5, as the video itself is. So a 100-frame clip freezes 90, a 50-frame clip 39, a 36-frame clip 34. The side that meets the generated part — the seam — is always kept and the far side is dropped: at `start` the clip keeps its **end** (drops its first frames), at `end` or `custom` it keeps its **start** (drops its last frames). Nothing of yours is replaced by generated frames: in the edit, put the dropped frames back from your original (the console says which). Tip: cut the clip to one of those lengths and nothing is trimmed. The clip is resized to the latent's size if needed.
- **Outputs:** `frozen_frames` (the clip's length) and `clip_start` (the frame where it starts). Your clip covers `clip_start` to `clip_start + frozen_frames - 1`; everything else is generated. With several clips, these are for the first one; the console lists every clip.
- **Several clips:** connect another clip to `video_2` and a `video_3` slot appears, and so on (up to 9 clips). Each has its own `position_N` (start, end or custom) and `frame_idx_N` (shown with custom), and its sound goes in `audio_N`. All clips are frozen at their places and everything between them is generated — e.g. clip 1 at the start, `video_2` at the end and the model makes the bridge between them. Clips must not overlap (the node says which ones do); a gap of under 17 frames between two clips gets a warning, as the model has very little room to join them. `clip_latent` is for the first clip only.
- **Audio:** connect the clip's audio and the audio_vae to keep its sound at the same position; without it, audio is generated for the whole video.
- **Faster with Long Generation or V2V:** windows that are completely frozen are skipped, but only when the kept part has its sound too. Connect the video's own audio, or ComfyUI's **Empty Audio** for silence, at least as long as the clip, with `audio_vae`. Without audio, H3 makes new sound there and those windows run.
- **`vae`:** the MiniMax H3 video VAE. Needed when a video is connected (`video`, `video_2`…); with only `clip_latent` you can leave it empty.
- **`clip_latent` (optional, instead of `video`):** the clip as an H3 latent — e.g. a video you generated, saved with Save Latent and loaded with Load Latent. It is used as it is, with its audio, so it is not decoded and encoded again: the frozen part is exactly what H3 made. It must be the same size as the video you generate (a latent cannot be resized). A longer latent is cut in whole 17-frame blocks, keeping the seam side.
- **With Long Generation:** works, with the clip at the `start`: window 1 starts from the clip, and timeline lines that lie mostly inside the clip are left out — so write the timeline for the extension (e.g. from `5s:` for a 5 s clip). A line that starts a little before the clip ends is moved to its end. Later windows only see the previous window's frames, not your clip, so they can drift from it; for a single extension, a plain sampler run is the safer choice.

**Use your original footage for the clip part.** The frozen frames go through the VAE once (encoded, then decoded with the rest), so they come back very slightly softer than your original — like re-saving a JPEG. In the edit, use your original clip from `clip_start` for `frozen_frames` frames and the generated video around it: the cuts line up in timing and motion.

</details>

<details>
<summary><h2>Reference to Video HiRes node</h2></summary>

**Minimax H3 Reference to Video HiRes (mo-akkakk)** is ComfyUI's **MiniMax H3 Reference to Video** with one extra setting. Use it in place of the native node, with the same inputs.

| `ref_video_size` | What the model gets |
|---|---|
| `native` (default) | Exactly the native node: reference videos at a 768-short-edge canvas (about 1 MP), whatever your output size. |
| `match` | Above ~1 MP: each reference video at your generation's pixel area (keeping its aspect), e.g. 1920x1088 at a 1920x1088 output instead of 1344x768. At 1 MP or below it equals `native`. A source smaller than that is never upscaled. |

- **Why:** at 2 MP and up, the native node makes the model follow a reference with less than half the output's pixels. With `match` it sees the full detail: in a first 1920x1080 test the result followed the input more closely everywhere in the frame (edge match 0.58 vs 0.50), about 9% sharper, with no offset.
- **Cost:** more reference tokens in every step of every window, so it is slower and uses more memory. Worth it when you follow a reference video closely at 2 MP and up; without tiles especially (with tiles, the V2V node's `plate` input already gives each tile full detail).
- **Only the model's reference changes.** The text encoder (Qwen) sees the video exactly as in the native node, so prompts behave the same. Reference images are untouched: with `ref_image_size` = `match` they already reach the model at your generation size.
- Each reference video is encoded once, directly at the larger size. The console shows *"reference video 1 given to the model at 1920x1088"* when it is active. Needs `vae` (without it, it behaves like the native node).
- It runs the native node underneath, so ComfyUI's own updates to Reference to Video reach it automatically.
- H3's reference pipeline normally uses ~1 MP reference videos, so larger ones are new ground: compare `native` and `match` on your shots.

</details>

<details>
<summary><h2>Multi Guide node</h2></summary>

**Minimax H3 Multi Guide (mo-akkakk)** does what ComfyUI's **Add Guide for MiniMax H3** does, for many guides in one node.

- Wire `positive`, `latent`, `vae` and `audio_vae` like Add Guide (positive and latent from Reference to Video or Image to Video), and its `positive` output on to the sampler (or the next node). `vae` is needed for image guides, `audio_vae` for audio guides.
- Connect an image to `guide_0`: a `guide_1` slot appears, and so on (up to 16). Each connected guide shows its own `frame_idx`.
- `frame_idx` = the frame to anchor that guide at. Negative counts from the end: `-1` = the last frame.
- A guide can also be a clip (an image batch): it is anchored as a clip of 5, 22, 39... (17k+5) frames starting at `frame_idx`, cropped down to that length, exactly like Add Guide. That is how a whole source video can be one guide, with edited single frames as further guides.
- Each guide is anchored exactly as the native Add Guide would anchor it, in slot order, so the result is the same as chaining one Add Guide per image. An error names the guide slot it is about.
- If you disconnect a guide or an audio in the middle, the ones below move up one slot and their frame indexes move with them.
- **Audio guides:** connect a soundtrack to `audio_0` and an `audio_1` slot appears, each with its own `audio_frame_idx` (where that audio starts; cropped to the video's remaining duration, like Add Guide). An audio at the same frame as an image guide joins it as one guide, exactly like Add Guide with both an image and an audio connected; an audio at any other frame is an audio-only guide.
- Works with the V2V and Long Generation nodes: each window gets the guides that fall inside it.

### until_step: release a guide after N steps

Each connected guide also shows an `until_step` (and each audio an `audio_until_step`): for how many sampling steps the guide is used.

- **-1** (default): every step, exactly like Add Guide.
- **0**: no step: the guide is switched off. Handy to test a run without it, without unplugging the image and losing its slot and `frame_idx`. No model connection needed.
- **N**: the guide is used for the first N sampling steps only, then left out. The early steps decide the composition (pose, layout, framing); the later steps decide the details (texture, lighting, grain). So the guide sets the frame up and the details are free to blend with the rest of the shot. Count it in your own steps: with an 8-step LoRA, `until_step` 3 holds the guide for steps 1–3; with a 20-step run you would pick a higher number for the same effect.
- An image and an audio at the same frame are one guide, but each keeps its own `until_step`: for example the picture can be released after step 3 while its sound stays for the whole run.
- **N needs the model routed through this node** (`model` in → `model` out, on to the sampler or the next model node). The order does not matter: before or after the V2V / Long Generation node gives the same result. If a guide has an `until_step` and the model is not connected, the node stops with a clear message instead of ignoring it.
- With windows, every window runs its own full schedule, so `until_step` counts within each window. With tiles (including `sync`), every tile follows the same rule.
- Only guides from this node are released. A V2V window carry is never released.

</details>

<details>
<summary><h2>Tests</h2></summary>

```
python custom_nodes/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles/tests/test_windows.py
```

Run this from the ComfyUI root. The tests run ComfyUI's real H3 conditioning, model and sampler code on CPU, with a tiny random-weight DiT and recording stand-ins for Qwen and the VAE. They check, among other things, that:

- a single window is bit-identical to native sampling;
- each window gets its own slice of the plate, and the overlap carry is correct;
- the per-window prompt shows only that window's frames, with timestamps from 0;
- it works through KSampler, and tiles work with full and partial sigmas;
- `tile_count` gives exactly the asked number of tiles, covering the frame with at least the chosen overlap;
- each tile's plate crop lands exactly on the tile, and is a plain slice when plate and output are the same size;
- with `plate`, every tile's reference is encoded from its exact crop of the plate, and `plate_scale` sizes it;
- with `tile_carry` = `sync`, a window is one sampling run over the whole frame: every model call is split into the tiles (each with its own crop of the references, frame guides and prompt) and the tiles' predictions are feather-blended after every step, so they converge on one picture; with `own_tile`/`blended` each tile is sampled on its own and continues from its own (or the blended) frames; the soundtrack comes from the first tile (or the input);
- Long Generation: the timeline is parsed and re-timed per window, each window's prompt is the scene plus the silent actions that run through it and the spoken lines that start in it, and first/last images go only to their own window.

</details>

<details>
<summary><h2>Credits</h2></summary>

The guide resize and the colour match are adapted from ideas in [LBH-123-AI's MMH3 Split Upscale](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (MIT). Cropping guide clips at 17-frame chunks follows the native MiniMaxH3ContextWindows support in ComfyUI.

</details>

<details>
<summary><h2>License</h2></summary>

MIT, © 2026 Mohamed ([mo-akkakk](https://registry.comfy.org/publishers/mo-akkakk)).

</details>
