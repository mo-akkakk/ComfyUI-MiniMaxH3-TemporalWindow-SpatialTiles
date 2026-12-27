// The timeline of the Minimax H3 Video Regenerate/Extend: H3's block rules and the edits, without any interface.
// A state is {total, clips: [{id, src, in, start, len}]}; every edit changes the state it is given.
// - a clip starts on a multiple of 17 and is 17k or 17k+5 frames long (5 or 1 for a very short video)
// - the total is 17k+5
// Every video has its own track (src is also the track). Clips on one track never overlap. Where clips on two tracks do,
// the higher track (the higher number) is what is used: see flat().
// frames: {src: number of frames in that video}
export const FPS = 24;
export const BLOCK = 17;
export const TRAINED_FRAMES = 362;

let nextId = 1;
export const newId = () => nextId++;
export const clone = (st) => ({ total: st.total, clips: st.clips.map((c) => ({ ...c })) });

// longest valid clip length <= n
export function snapLength(n) {
    if (n < 1) return 0;
    if (n < 5) return 1;
    const plus5 = n - ((n - 5) % BLOCK);
    return n >= BLOCK ? Math.max(plus5, n - (n % BLOCK)) : plus5;
}

// shortest valid video length >= n
export const snapTotal = (n) => Math.max(22, 5 + BLOCK * Math.ceil((n - 5) / BLOCK));

const blocks = (c) => Math.max(1, Math.floor(c.len / BLOCK));
const blockEnd = (c) => c.start + BLOCK * blocks(c);
export const clipEnd = (c) => c.start + c.len;
export const lastEnd = (st) => st.clips.reduce((m, c) => Math.max(m, clipEnd(c)), 0);
export const clipAt = (clips, f) => clips.find((c) => f >= c.start && f < clipEnd(c));

// What is used of the tracks, as clips in order that do not overlap; `id` is the clip each one is a part of.
// It is decided block by block. The extra 5 frames of a clip give way to a clip that goes on through that block, so no
// 12-frame hole is left between them.
export function flat(st) {
    const out = [];
    const top = [...st.clips].sort((a, b) => b.src - a.src);
    for (let f = 0; f < st.total; f += BLOCK) {
        const end = Math.min(f + BLOCK, st.total);
        const here = top.filter((c) => c.start <= f && clipEnd(c) > f);
        const c = here.find((x) => clipEnd(x) >= end || x.len < BLOCK) ?? here[0];
        if (!c) continue;
        const stop = Math.min(clipEnd(c), end);
        const last = out.at(-1);
        if (last?.id === c.id && clipEnd(last) === f) last.len = stop - last.start;
        else out.push({ id: c.id, src: c.src, in: c.in + f - c.start, start: f, len: stop - f });
    }
    return out;
}

// Puts clips in order, drops the extra 5 frames of a clip that now touches the next one on its track, and fits the end:
// a clip that ends 5 frames before the video does takes them when its footage has them.
export function tidy(st, frames) {
    st.clips.sort((a, b) => a.start - b.start || a.src - b.src);
    for (const c of st.clips) {
        const next = after(st, c);
        const room = Math.min(next ? next.start - c.start : Infinity, frames[c.src] - c.in);
        if (c.len > room) c.len = snapLength(room);
    }
    st.total = snapTotal(Math.max(st.total, lastEnd(st)));
    for (const c of st.clips) {
        if (c.len % BLOCK === 0 && st.total - clipEnd(c) === 5 && c.in + c.len + 5 <= frames[c.src]) c.len += 5;
    }
    return st;
}

// the clips before and after c on its track
const before = (st, c) => st.clips.filter((x) => x.src === c.src && x.start < c.start).at(-1);
const after = (st, c) => st.clips.find((x) => x.src === c.src && x.start > c.start);

// the frames that no track fills
export function gaps(st) {
    const out = [];
    let at = 0;
    for (const c of flat(st)) {
        if (c.start > at) out.push({ start: at, end: c.start });
        at = clipEnd(c);
    }
    if (at < st.total) out.push({ start: at, end: st.total });
    return out;
}

// every video whole on its own track, one after another
export function initial(frames) {
    const st = { total: 22, clips: [] };
    for (const src of Object.keys(frames).map(Number).sort((a, b) => a - b)) {
        addVideo(st, frames, src, st.clips.reduce((m, c) => Math.max(m, blockEnd(c)), 0));
    }
    return st;
}

// a whole video on its track, at the free place nearest to `want`
export function addVideo(st, frames, src, want) {
    const c = { id: newId(), src, in: 0, start: 0, len: snapLength(frames[src]) };
    st.clips.push(c);
    move(st, frames, c.id, want);
    return c;
}

// moves a clip to the free place on its track nearest to `want`; it can jump over other clips
export function move(st, frames, id, want) {
    const c = st.clips.find((x) => x.id === id);
    const free = (s) => s >= 0 && st.clips.every((o) => o === c || o.src !== c.src || s + BLOCK * blocks(c) <= o.start || blockEnd(o) <= s);
    const mid = Math.max(0, want) / BLOCK;
    const near = Math.round(mid);
    const step = mid >= near ? 1 : -1;      // of two places equally far, the one on the pointer's side first
    for (let d = 0; ; d++) {
        const s = [near + step * d, near - step * d].map((b) => b * BLOCK).find(free);
        if (s !== undefined) {
            c.start = s;
            return tidy(st, frames);
        }
    }
}

// moves the clip's left edge; the footage stays where it is on the timeline
export function trimLeft(st, frames, id, want) {
    const c = st.clips.find((x) => x.id === id);
    const prev = before(st, c);
    const low = Math.max(prev ? blockEnd(prev) : 0, c.start - Math.floor(c.in / BLOCK) * BLOCK);
    const high = c.start + BLOCK * (blocks(c) - 1);
    const s = Math.min(high, Math.max(low, Math.round(want / BLOCK) * BLOCK));
    c.in += s - c.start;
    c.len -= s - c.start;
    c.start = s;
    return tidy(st, frames);
}

export function trimRight(st, frames, id, want) {
    const c = st.clips.find((x) => x.id === id);
    const next = after(st, c);
    const room = Math.min(next ? next.start - c.start : Infinity, frames[c.src] - c.in);
    const max = snapLength(room);
    const len = Math.min(max, Math.max(Math.min(BLOCK, max), want - c.start));
    const below = snapLength(len);
    const above = below % BLOCK === 0 ? below + 5 : below + 12;
    c.len = above <= max && above - len < len - below ? above : below;
    return tidy(st, frames);
}

// frame where a split at `f` would fall, or null when the clip is too short
export function splitPoint(c, f) {
    const n = blocks(c);
    if (n < 2) return null;
    return c.start + BLOCK * Math.min(n - 1, Math.max(1, Math.round((f - c.start) / BLOCK)));
}

export function split(st, frames, id, f) {
    const c = st.clips.find((x) => x.id === id);
    const at = c && splitPoint(c, f);
    if (!at) return null;
    const right = { id: newId(), src: c.src, in: c.in + at - c.start, start: at, len: clipEnd(c) - at };
    c.len = at - c.start;
    st.clips.push(right);
    tidy(st, frames);
    return right;
}

export function remove(st, frames, id) {
    st.clips = st.clips.filter((c) => c.id !== id);
    return tidy(st, frames);
}

// takes everything out, on every track, where clip `id` is
export function regenerate(st, frames, id) {
    const c = st.clips.find((x) => x.id === id);
    const from = c.start;
    const to = Math.max(blockEnd(c), clipEnd(c) === st.total ? st.total : 0);
    const keep = [];
    for (const x of st.clips) {
        if (x === c) continue;
        if (blockEnd(x) <= from || x.start >= to) {
            keep.push(x);
            continue;
        }
        if (x.start < from) keep.push({ ...x, len: from - x.start });
        const left = clipEnd(x) - to;
        if (left >= BLOCK) keep.push({ ...x, id: newId(), in: x.in + to - x.start, start: to, len: left });
    }
    st.clips = keep;
    return tidy(st, frames);
}

// other footage of the same video, from frame `first`, at the same place
export function slip(st, frames, id, first) {
    const c = st.clips.find((x) => x.id === id);
    c.in = Math.max(0, Math.min(frames[c.src] - c.len, Math.round(first) || 0));
    return tidy(st, frames);
}

// takes a gap out: what comes after it, on every track, moves up
export function closeGap(st, frames, gap) {
    const to = st.clips.filter((c) => c.start < gap.start).reduce((m, c) => Math.max(m, blockEnd(c)), 0);
    const later = st.clips.filter((c) => c.start >= gap.end);
    if (later.length) {
        const by = gap.end - to;
        for (const c of later) c.start -= by;
        st.total -= by;
    } else {
        st.total = 22;
    }
    return tidy(st, frames);
}

export function setTotal(st, frames, n) {
    st.total = snapTotal(Math.max(n || 0, lastEnd(st)));
    return tidy(st, frames);
}

// what the person should know before running
export function notes(st) {
    const out = [];
    const list = gaps(st);
    if (!list.length) out.push("Every frame is kept, so there is nothing to generate yet. Mark a part to regenerate.");
    if (list.some((g) => g.start > 0 && g.end < st.total && g.end - g.start < BLOCK)) {
        out.push("A gap between two clips is under 17 frames. H3 has very little room to join them.");
    }
    if (st.total > TRAINED_FRAMES) {
        out.push(`Longer than ${TRAINED_FRAMES} frames (15 s), the longest video H3 was trained on.`);
    }
    return out;
}

// clips: what the node uses. tracks: the clips as they are in the editor, also where another track covers them.
export function toJson(st) {
    const plain = (list) => list.map(({ src, in: first, start, len }) => ({ src, in: first, start, len }));
    return JSON.stringify({ version: 2, total: st.total, clips: plain(flat(st)), tracks: plain(st.clips) });
}

// version 1 had no tracks: its clips go to their videos' tracks
export function parse(text) {
    try {
        const d = JSON.parse(text);
        const list = d.tracks ?? d.clips;
        if (!Number.isInteger(d.total) || !Array.isArray(list)) return null;
        const clips = list.map((c) => ({ id: newId(), src: c.src, in: c.in, start: c.start, len: c.len }));
        return clips.every((c) => [c.src, c.in, c.start, c.len].every(Number.isInteger)) ? { total: d.total, clips } : null;
    } catch {
        return null;
    }
}

// a saved timeline on the videos connected now: [state, whether something no longer fitted]
export function fit(st, frames) {
    const was = toJson(st);
    st.clips = st.clips.filter((c) => frames[c.src] > c.in);
    tidy(st, frames);
    return [st, toJson(st) !== was];
}

export function summary(text) {
    const st = parse(text);
    if (!st) return "No timeline yet";
    const g = gaps(st).length;
    const n = flat(st).length;
    return `${n} ${n === 1 ? "part" : "parts"} kept, ${g} regenerated, ` +
        `${st.total} frames (${(st.total / FPS).toFixed(1)} s)`;
}
