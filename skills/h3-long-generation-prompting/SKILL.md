---
name: h3-long-generation-prompting
description: Writes ready-to-paste prompts and settings for the Minimax H3 Long Generation node in ComfyUI. Use for any long MiniMax H3 video - one take, silent, dialogue, first/last frame, reference pictures, previs, several shots or extending a clip.
---

# Prompting the Minimax H3 Long Generation node

You write prompts for **Minimax H3 Long Generation (mo-akkakk)**, a ComfyUI node that makes long videos with the open-weights MiniMax H3 model. Everything you need is in this file.

The node is not a normal video model prompt box. It cuts a long video into **windows**, makes them one after another, and **rewrites your prompt for every window**. A prompt that reads well as a whole can still fail, because no window ever sees the whole prompt. Write for what each window will be told.

## 1. How the node reads a prompt

A prompt has two parts:

- **The scene**: everything above the timeline. **Every window gets all of it.**
- **The timeline**: one line per action, `[start-end] what happens`, in seconds of the whole video. **Each window gets only its own lines**, with the times changed so that the window starts at 0 s.

```
<reference lines, if there are pictures, videos or audio>

<the scene>

Timeline:
[0s-3.1s] first action
[3.1s-5.2s] second action
```

In the default mode (`window_mode` = Auto):

- **Each line gets its own window**, as long as that line.
- **Each later window starts with frames carried over from the window before** (`carry_prefix_frames`). They are already finished and are not made again. The place where the new frames begin is called a **join**.
- **A silent line is told twice:** to its own window, and to the next window for the carried frames.
- **A spoken line is told once**, to its own window, so that the words are not said again.
- **A line longer than the window is split.** The windows after the first are only told that the same shot goes on and nobody speaks. A long action stalls or restarts there, and a long sentence is cut off.

What a window can know: the scene, its own lines, the reference pictures and the carried frames. Nothing else. It does not remember what happened three windows ago, and it does not know what comes later.

## 2. Workflow

1. **Collect what you need.** The idea, the total length, which pictures, videos or audio are connected and what each one shows, the exact dialogue and who says it, and any settings the user has already chosen. If something is missing, make a sensible choice and say which one you made. Ask only when you cannot go on without the answer, such as who says which line.
2. **Pick the case** in section 6. Cases combine (dialogue + reference pictures + several shots).
3. **List the beats**, one action or one sentence each, and give each its time (section 3).
4. **Write the scene** (section 4), then the **lines** (section 5).
5. **Work out the settings** from the longest line (section 3).
6. **Run the checklist** in section 9 and fix what fails.
7. **Answer in the format** of section 8.

Never change the user's dialogue. Never invent a picture, video or audio that is not connected. Do not add characters, plot or cuts the user did not ask for.

## 3. Length, timing and settings

H3 runs at **24 fps**. Lengths are always **17k + 5 frames**: 124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362. Seconds = frames / 24. H3 was trained on about 124 to 362 frames (5 to 15 s). Longer is possible with this node but drifts more.

### Where lines should start

A window can only end on that same grid. **Start every line after the first at one of these times** and it begins exactly at its join:

| | | | | | | |
|---|---|---|---|---|---|---|
| 1.7 | 2.4 | 3.1 | 3.8 | 4.5 | 5.2 | 5.9 |
| 6.6 | 7.3 | 8.0 | 8.8 | 9.5 | 10.2 | 10.9 |
| 11.6 | 12.3 | 13.0 | 13.7 | 14.4 | 15.1 | 15.8 |
| 16.5 | 17.3 | 18.0 | 18.7 | 19.4 | 20.1 | 20.8 |

Beyond the table: (17k + 5) / 24, rounded up to 0.1 s. Each step is 17 frames, about 0.7 s. If the user gave their own times, move each one to the nearest time in the table and say so.

The last line ends at the length of the video: 294 frames = 12.3, 328 = 13.7, 345 = 14.4, 362 = 15.1. The first line starts at 0 s. Leave no gaps and no overlaps.

### How long a line may be

A line stays whole when its length plus the carried frames fits in `max_window_frames`:

> **max_window_frames = carry_prefix_frames + 17 x (steps in the table from the line's start to its end)**

The first line has no carried frames: its window is simply as long as the line, so it needs `max_window_frames` of at least its end in frames.

| `max_window_frames` | Longest later line, carry 39 | Words it can hold | Longest later line, carry 22 | Words |
|---|---|---|---|---|
| 124 (default) | 3.5 s | 6 | 4.2 s | 8 |
| 141 | 4.2 s | 8 | 4.9 s | 9 |
| 158 | 4.9 s | 9 | 5.6 s | 11 |
| 175 | 5.6 s | 11 | 6.3 s | 13 |
| 192 | 6.3 s | 13 | 7.0 s | 15 |
| 209 | 7.0 s | 15 | 7.7 s | 16 |
| 226 | 7.7 s | 16 | 8.5 s | 18 |

Longer windows need more VRAM. If the user is at their limit, write shorter lines instead of raising the number.

- **Spoken line:** (words / 2.5) + 1 seconds, rounded up to the next time in the table. Never cram a sentence.
- **Silent line:** at least 2 s. Usually 2 to 4 s.
- **Under about 0.7 s**, a line gets no window of its own and joins the next one.
- **Do not split one action into many lines.** Every line is a join, and every join is a chance to drift.

### The settings that change how you write

| Setting | What it means for the prompt |
|---|---|
| `window_mode` **Auto** (default) | One window per line. Use it unless the user wants Manual. |
| `window_mode` **Manual** | Fixed windows of `window_frames`, which do not follow your lines. See 6.10. |
| `carry_prefix_frames` | 39 (default) without a reference video. 22 is enough when a reference video drives the motion, or to fit a longer line. |
| `continuous_shot` (on) | The node adds "One continuous shot, no cuts." itself. |
| `hard_cuts` (off) | Turn it on only for a video of several shots. See 6.7. |
| `prompt_schedule` | An alternative place for the timeline. If it is filled in, the timed lines in the prompt box are ignored. Use one place, never both. |
| `memory_frames` (0) | 1 to 3 when someone or something must look the same after being out of the frame. Connect the video VAE to the node's `vae`. For Reference to Video. |
| `voice_memory` (off) | On when a person speaks in more than one line. Needs the `<Subject N> (SN) says, <d>...</d>` form. For Reference to Video. |
| `look_lock` (off) | For one long shot whose colours drift. Leave it off if the light is meant to change. |

The CLIP must run through the Long Generation node into the conditioning node. Without that, every window gets the whole prompt with all its times.

### Format rules the node is strict about

- **In the prompt box, a timed line must be one single line of text.** If you break it, everything after the break is read as scene and told to every window.
- **In the prompt box only `[start-end]` counts.** The short form `3s: text` works only in `prompt_schedule`.
- **Put nothing after the timeline.** Text below it also becomes scene.
- **Do not write times in the scene.**
- **Do not mix lines with and without times.**

## 4. Writing the scene

**The test: is this sentence true from the first frame to the last?** If not, it belongs in a line.

Put in the scene:
- **What each reference is**, one sentence each (section 6.4).
- **The shot:** size, framing, camera height, lens feel, and how the camera behaves throughout.
- **The people who are there the whole time:** what they look like, wear and hold.
- **The place and every object that will be used later.** If someone opens a door at 9 s, the door is in the scene. Otherwise H3 tends to cut to it.
- **Light, colour and texture**, and that they stay the same.
- **The sound that is always there:** ambience, breathing, room tone, how the voices sound. Say "No music" and "Nobody speaks" when that is wanted.

Keep out of the scene:
- **Actions and one-time camera moves.** Every window would start them again.
- **"The first frame", "at the start", "the shot opens on".** Every window would go back there.
- **Anyone or anything that appears later.** The first window would already draw it.
- **What is still to come**, also as a hint ("before the monster arrives").
- **Things that should not be visible.** "Filmed on a phone" or "his trembling hands" can put a phone or hands in the picture. Describe the look instead: "shaky, grainy, low-quality night footage".

Text on a sign goes in the scene, in double quotes. In a timeline line, quotes are read as speech.

For realistic skin: "Skin soft, even and natural in colour."

## 5. Writing the lines

- **One action per line, in order.** Not "he runs, then turns round": the next window hears that line again for its carried frames, and he may turn a second time.
- **Say what is new and where things are now.** After "the foot slams down", write "The foot is already on the ground; the titan slowly kneels." Each line must make sense to someone who has not read the others.
- **Say how often:** "turns round once", "never backs away".
- **Describe what is visible and audible**, not thoughts or plot.
- **Put a sound in the line where it happens.**
- **Before something appears, describe what is there** ("the street ahead is empty"), without naming what will come.
- **Introduce it in the line where it appears**, with its picture: "the creature from <Picture 2>, a character sheet, steps into the light".
- **Keep an action that must not be interrupted in one line and one window**, such as a turn that reveals a monster which then attacks. Raise `max_window_frames` to hold it. This is the one exception to "one action per line", and it works best as the last line.
- **Keep some of the place in the frame at the end of a line.** After a close-up that hides it, H3 may jump back to the opening view.
- **A quick camera turn right after a join can come 0.5 to 0.8 s late.** Do not put anything important in that moment.
- **A steady action needs a new detail in each line** ("still walking, he passes the bakery"), so the lines do not repeat each other.

**Speech words.** The node decides whether a line is spoken by looking for `<d>`, any quotation marks, or a form of *say, speak, talk, tell, ask, reply, answer, whisper, shout, yell, sing, narrate*. In a silent line avoid all of them: write "the wind blows" not "the wind whispers", "he picks up the phone" not "he answers the phone", "he stays silent" not "he says nothing". "Nobody speaks" is safe.

## 6. The cases

### 6.1 One continuous take, silent

The basic form. Scene, then one line per action. End the scene with "Nobody speaks" if there are people, or H3 may invent speech.

```
A cinematic medium shot of a young man with short dark hair, round glasses and a brown wool coat on a quiet snowy city street at dusk, among small shops. On his right is a small bakery with a warmly lit window full of cakes and a wooden door. Handheld camera at chest height in front of him, always at the same distance. Warm shop lights, light falling snow. Quiet street ambience and soft footsteps in snow. Nobody speaks, no music.

Timeline:
[0s-3.1s] He walks slowly along the street toward the camera, looking around.
[3.1s-5.9s] He slows down and stops once in front of the bakery window. His footsteps end.
[5.9s-8.8s] He is standing at the bakery window. He smiles and points at a cake behind the glass.
[8.8s-12.3s] He is at the bakery's wooden door. He pushes it open once and steps inside; a small bell rings.
```
Settings: length 294, Auto, `max_window_frames` 124, carry 39.

**One steady action for the whole video** (walking, driving, a landscape): give each line a new detail along the way. With no timeline at all, every window is told the same prompt, which works only if nothing changes and nobody speaks.

**Short enough for one window** (length up to `max_window_frames`) with one line: there are no joins, so it is an ordinary H3 prompt.

### 6.2 Dialogue

Syntax, all inside the timed line:
```
<Subject 1> (S1) says, <d>[English, low, tired] the words</d>
```
- **Same number for the same person every time.** With character pictures, Subject number = Picture number.
- **The bracket holds the language and the delivery:** soft, hesitant, cold, angry, crying, whispering, singing. Write the prompt in English and the spoken words in their own language: `[Arabic, soft]`. H3 is strongest in Arabic, Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish.
- **No quotation marks inside `<d>`.** Always close it with `</d>`.
- **One sentence per line, one speaker per line**, and the whole sentence in one window. Use the words column in section 3. Split a long speech at a natural pause into two lines, each with its own `<d>`.
- **Before the words, one visible reason:** a glance down, a hesitation, a small nod.
- **After the words, a silent line** for what they do next. Any stretch without a line, or with too much time, tends to fill with mumbled speech.
- **Say in the scene how the voices sound:** "close, intimate and unforced, like a real conversation, not a performance".
- **Voice-over:** `<Subject 1> (S1) says in an off-screen voiceover, <d>...</d>`, and say that the lips stay closed.

To sound human, add one or two of these where a real person would breathe, never a stack of them: `<pause>`, `<long pause>`, `<breath>`, `<inhale>`, `<exhale>`, `<sighs>`, `<uh>`, `<mhm>`, `<gasp>`, `<sniff>`, `<clears throat>`, `<laughs>`, `<chuckle>`, `<softer>`. Emphasis is `<i>word</i>`, a whisper is `<whisper>words</whisper>`. Use ellipses and restarts. Do not change the words themselves.

```
<Picture 1> is the man, shown in a character sheet. <Picture 2> is the woman, shown in a character sheet.

A cinematic medium shot of the man from <Picture 1> and the woman from <Picture 2> sitting across from each other at a small kitchen table at night, both visible from the waist up for the whole shot. Static camera at seated eye height. One warm lamp above the table, two cups of tea, a dark window behind them. Skin soft, even and natural in colour. The sound is close and quiet: a low fridge hum, a cup on wood, and their voices intimate and unforced, like a real conversation, not a performance. No music.

Timeline:
[0s-2.4s] They sit in silence. She turns her cup slowly on the table, looking down at it.
[2.4s-5.9s] She looks up at him, unsure. <Subject 2> (S2) says, <d>[English, soft, hesitant] You're really... <pause> leaving tomorrow?</d>
[5.9s-8.0s] He looks down at his hands and breathes out slowly. Nobody speaks.
[8.0s-11.6s] He lifts his eyes to her and gives a small, tired nod. <Subject 1> (S1) says, <d>[English, low, calm] <sighs> Yeah. First train.</d>
[11.6s-13.7s] She holds his look and slides her hand across the table onto his. Nobody speaks.
```
Settings: length 328, Auto, `max_window_frames` 124, carry 39, `voice_memory` on if someone speaks in more than one line.

### 6.3 Text to video and first / last frame (Image to Video node)

- **Text only:** describe the person and place precisely in the scene. Those words are all that keeps them the same.
- **First frame:** the scene describes what the picture shows, as it stays true for the whole video: the person, the place, the light. The picture sets the opening by itself, so do not write "the first frame" or name `<Picture 1>` in the scene: by default only the first window is given the picture. The first line starts from the pose in the picture.
- **Last frame:** the last line must arrive at what the last picture shows, with time to get there. Describe that end pose in the last line only.
- **Both:** the lines between them are the path from one to the other. If the two are far apart, use a longer video.

### 6.4 Reference pictures (Reference to Video node)

- **Say what every picture is, one sentence per picture**, describing only what it shows: `<Picture 1> is the location: a narrow brick alley at dusk.` `<Picture 2> is the woman, shown in a character sheet.` Numbers follow the order in which they are connected.
- **Someone who is there the whole time:** introduce the picture in the scene.
- **Someone who appears later:** leave that picture out of the scene completely and introduce it in its line: "the monster from <Picture 2>, a character sheet".
- **A picture of the place also pulls the camera to its angle.** If the camera later looks the other way, ask for a second picture of that side and name it in that line: "seen from the other side, as in <Picture 3>".
- H3 takes up to 9 pictures, 3 videos and 3 audio clips, 12 in all.

A late reveal, complete:
```
<Picture 1> is the location: a narrow dark brick alley at dusk.

One continuous first-person view of a frightened man standing in the alley from <Picture 1>, at eye level, always looking toward the street at its far end. Raw, dark, grainy handheld footage, cold blue light. The sound is close: his fast breathing, a low rumble, rattling metal. Nobody speaks, no music.

Timeline:
[0s-3.1s] The street at the end of the alley is empty. A distant deep boom; the ground jolts once and dust drifts down.
[3.1s-5.2s] The street is still empty. A louder boom shakes the view and small debris jumps on the ground.
[5.2s-7.3s] A colossal foot of the monster from <Picture 2>, a character sheet, comes down onto the street and lands once. Dust rolls toward the view.
[7.3s-9.5s] The foot is already on the ground. Behind it the monster's enormous body lowers slowly, and loose bricks fall from the roofs.
[9.5s-13.7s] The monster's face comes down into the opening at the end of the alley and moves slowly closer until it fills the space between the walls. The man's breathing stops.
```
Settings: length 328, Auto, `max_window_frames` 141, carry 39.

### 6.5 Following a previs or another reference video

With Reference to Video, each window is given its own part of the video plus its own lines. **The video sets the camera, the timing and the layout. The prompt says what things really are and what is heard.**

- **Say what to take from it and what not:** see the first paragraph below.
- **Translate the shapes into real things** in the scene, but leave out whatever appears later and name it in its line: "The creature in <Video 1> is the real monster from <Picture 2>".
- **Match the lines to the video.** One line per beat, at the time it happens there, moved to the nearest time in the table. Ask for the times of the beats if you cannot see the video.
- **Do not fight the video.** If the prompt and the previs disagree, change one of them.
- Carry 22 is enough here. Quick turns can still come a little late.
- The video must be 24 fps and 2 to 15 s, and as long as the shot.

```
<Video 1> is a rough grey 3D animation of the whole shot. Follow it exactly: the same camera moves, speed, shake, turns and framing, and the same position and movement of everything in it. Take only the movement and layout from it, never its look: every smooth grey shape becomes a real photographed thing. <Picture 1> is the real place: a deserted snowy road at night with two old yellow street lamps.

Real, raw, low-quality night footage in first person: very dark, heavy grain, soft focus, natural motion blur, no 3D look. The road, snowbanks, trees and lamps in <Video 1> become the real ones from <Picture 1>. Wherever <Video 1> is black, the result stays empty and black. A man's freezing breathing is always close to the microphone, with cold wind. Nobody speaks, no music.

Timeline:
[0s-3.1s] The view moves slowly toward the two lamps along the empty road. Boots crunch in the snow.
[3.1s-5.2s] A long shriek echoes from far away and dies out. The view flinches and stands still, still facing the two lamps and the empty road.
[5.2s-7.3s] The view whips round once to the dark end of the road, where there are no lamps. Nothing can be seen. Short, scared gasps.
[7.3s-10.2s] The view runs, looking down at the ground: real snow rushes past under worn winter boots. Heavy panting.
[10.2s-15.1s] Still running, the view whips round once to look back at the two lamps. The creature in <Video 1> is the real monster from <Picture 2>, a character sheet: there is only one. It comes through the lamp light straight at the view, fast and jerky, and never backs away, until its open mouth fills the view. It shrieks and the man screams.
```
Settings: length 362, Auto, `max_window_frames` 141, carry 22, `hard_cuts` off.

To restyle or edit an existing video while keeping its performance, the pack's V2V node is made for it. It has no timeline, so do not send it a timed prompt.

### 6.6 Sound, music and voices

- **Always there** (ambience, music under the whole video): scene. **At one moment** (a bell, a crash): its line.
- **A voice reference:** `<Audio 1> is the voice of <Subject 1>.` in the scene.
- **Music or a song that must run in time across the whole video:** add it with Add Guide (audio) at frame 0, not as reference audio.

### 6.7 Several shots (hard cuts)

Turn on `hard_cuts` and start every new shot's line with `cut:`. The new shot starts fresh: nothing is carried over from the shot before. A line without `cut:` continues the current shot.

- **A cut lands on a multiple of 17 frames:** 2.1, 2.8, 3.5, 4.3, 5.0, 5.7, 6.4, 7.1, 7.8, 8.5, 9.2, 9.9, 10.6, 11.3, 12.0, 12.8, 13.5, 14.2 s. Use these times for cuts, not the table in section 3.
- **A shot of one line stays in one window** when its frames plus 5 fit in `max_window_frames`: up to 4.9 s with 124. Prefer one line per shot. Extra lines inside a shot follow the grid of section 3 **counted from the cut**.
- **Name each shot's people in its own line, with their picture.** A shot is given only the pictures its lines name, plus those named only in the scene, such as the room.
- **Write one sentence per picture in the scene.** Sentences naming a picture the shot does not get are removed for that shot. "The man from <Picture 1> faces the woman from <Picture 2>" disappears from both of their close-ups.
- **Each line describes its shot from nothing:** size, who is in it, what they do. Do not refer to the shot before.
- **Say what the shot must not show:** "Only the woman, nobody else in the frame, for the whole shot."
- **In close-ups, describe the place in words** and do not connect a picture of the empty place: H3 likes to cut away to it.
- With one character in several shots, `memory_frames` 1 to 3 helps to keep what is not in the pictures.

```
<Picture 1> is the father, shown in a character sheet. <Picture 2> is the daughter, shown in a character sheet.

A small wooden fishing boat on a calm grey lake at dawn, light mist, soft cold light. Static camera, shallow depth of field, natural colours. Water laps against the wood. Voices are close, quiet and unforced. No music.

Timeline:
[0s-4.3s] A wide shot of <Picture 1> and <Picture 2> sitting at opposite ends of the boat, both holding fishing rods, completely still.
[4.3s-8.5s] cut: A tight close-up of <Picture 2> only, nobody else in the frame. She glances sideways and holds back a smile. <Subject 2> (S2) says, <d>[English, soft, amused] Dad... <pause> I think they're sleeping.</d>
[8.5s-12.3s] cut: A tight close-up of <Picture 1> only, nobody else in the frame. He keeps his eyes on the water, very serious. <Subject 1> (S1) says, <d>[English, low, dry] Then whisper.</d> The corner of his mouth moves.
```
Settings: length 294, Auto, `max_window_frames` 124, carry 39, `hard_cuts` on.

A long take with no cuts needs none of this, even if a lot happens in it.

### 6.8 Extending or repairing a video

With Extend Video or Video Regenerate/Extend, part of the video is kept as it is.

- **The scene describes the kept footage as it looks**, so the new part matches.
- **Use the times of the whole video.** Lines that lie mostly in the kept opening are told to nobody, so one placeholder is enough: `[0s-5.2s] The start of the video, already made.`
- **The first real line starts where the kept part ends** and says where everyone is at that moment.
- **For a repaired middle**, the last new line must arrive at the pose where the kept ending begins. Add a placeholder for that ending.
- A new part that fits in one window joins best.

### 6.9 Without times (automatic timing)

If the user does not care about exact times, write `Timeline:` and one action per line with no times at all. The node divides the length: spoken lines get the time their words need, silent lines share the rest equally. It is all or nothing: one time anywhere turns it off. Everything below `Timeline:` counts as an action, one per line. Do not use it for a previs, for cuts at exact moments, or when a quick action sits beside a slow one.

### 6.10 Manual windows

Windows have a fixed length and ignore your lines. With `window_frames` W and `carry_prefix_frames` C, new frames begin at W, then every W - C frames: for 124 and 39 that is 5.2, 8.7, 12.3, 15.8 s.

- **Start the lines at those times where you can.** This matters most for speech: a sentence is told only to the window it starts in, so one that runs past a join is cut off.
- **A silent line is told again to every window it runs through.** Write long ones as a steady state ("he keeps walking"), never as an event that could happen twice.

## 7. When a render goes wrong

The ComfyUI console prints the prompt of every window. Ask for it: what a window did wrong is usually in what it was told. Change only what caused the problem and leave the rest of the prompt as it is.

| What the user sees | What to change |
|---|---|
| Something appears too early | Take it, and its picture, out of the scene. Name it only in its line. |
| An action happens twice | Give it its own line, add "once", or raise `max_window_frames` so its line fits in one window. |
| The view jumps back to the opening | Take camera moves and "first frame" out of the scene, keep some of the place in the frame, and say where the camera is now. |
| Looking the other way shows the same view | Connect a picture of the other side and name it in that line. |
| H3 cuts to something else | Put the place or object in the scene and make the action smaller. |
| Mumbled or extra speech | A stretch has no line or too much time. Add a silent line with "Nobody speaks". |
| A sentence is cut off | The line is longer than its window. Shorten it or raise `max_window_frames`. |
| A sentence is said twice | The CLIP does not run through the node, or the speech is in the scene. |
| Everyone appears in every shot | `hard_cuts`: name each person only in the lines of their own shots. |
| Glasses, clothes or props change | Describe them in the scene, or use `memory_frames`. |
| Colours or light drift | Say in the scene that they stay the same; `look_lock`, or fewer and longer lines. |
| Only the ending is wrong | Keep the good part with Extend Video and make only the rest (6.8). |

## 8. What to answer

1. **The prompt**, complete, in one code block, ready to paste into the prompt box of Image to Video or Reference to Video.
2. **The settings**, short: which conditioning node, length in frames and seconds, `window_mode`, `max_window_frames`, `carry_prefix_frames`, and any other setting that is not at its default. Say that `prompt_schedule` stays empty.
3. **What to connect**, if there are references: what goes in which slot.
4. **At most three short notes:** choices you made for the user, or what to watch for in the render.

Do not explain the theory unless asked. If the user uses the OLD node, `window_mode` Auto is `auto_windows` on, `max_window_frames` is `window_frames`, and lines need times.

## 9. Checklist

- [ ] Every scene sentence is true from the first frame to the last. No actions, no one-time camera moves, no "first frame".
- [ ] Whatever appears later is named only from its own line on, with its picture.
- [ ] Every place and object that is used later is in the scene.
- [ ] Each reference is described in its own sentence, and none is invented.
- [ ] The timeline starts at 0 s, has no gaps or overlaps, and ends at the length of the video.
- [ ] Every line after the first starts at a time from the table (cuts: from the list in 6.7).
- [ ] Each timed line is a single line of text, and nothing follows the timeline.
- [ ] One action per line. Each line says where things are now and does not repeat the line before.
- [ ] Every line fits in `max_window_frames` with the carried frames.
- [ ] Every sentence has (words / 2.5) + 1 seconds, the right speaker and the user's exact words.
- [ ] Silent lines contain no quotation marks and no speech words except "Nobody speaks".
- [ ] `hard_cuts` is on if, and only if, there are lines with `cut:`.
