// Minimax H3 Video Regenerate/Extend (mo-akkakk): the node's button and the editor window.
// The button runs only the nodes the videos come from (through a hidden MiniMaxH3TimelineRead node with the same links),
// so nothing is generated; while those nodes are unchanged it opens again without running anything.
// Every edit is written into the node's "timeline" widget at once, which is stored in the workflow.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import * as M from "./timeline_model.js";

const NODE = "MiniMaxH3TimelineEditor";
const READER = "MiniMaxH3TimelineRead";

const CSS = `
.h3tl { position: fixed; inset: 0; z-index: 10000; display: flex; background: #000a; color: #e8e9ec; font: 14px/1.4 system-ui, sans-serif; }
.h3tl * { box-sizing: border-box; }
.h3tl-win { outline: 0; margin: auto; width: min(1500px, 96vw); max-height: 96vh; overflow: auto; background: #1f2125; border: 1px solid #44474f; border-radius: 10px; padding: 16px 22px; }
.h3tl-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.h3tl-sp { flex: 1; }
.h3tl button { background: #3b3e47; color: inherit; border: 0; border-radius: 6px; padding: 7px 13px; font: inherit; cursor: pointer; }
.h3tl button:hover:not(:disabled) { background: #4a4e59; }
.h3tl button:disabled { opacity: .4; cursor: default; }
.h3tl button:focus-visible, .h3tl input:focus-visible { outline: 2px solid #fff; }
.h3tl button.h3tl-main { background: #e8a33d; color: #1a1408; font-weight: 600; }
.h3tl button.h3tl-main:hover:not(:disabled) { background: #f3b659; }
.h3tl input[type=number] { width: 76px; background: #141518; color: inherit; border: 1px solid #555963; border-radius: 5px; padding: 5px 7px; font: inherit; }
.h3tl-mid { display: flex; gap: 18px; margin: 12px 0; height: min(42vh, 420px); }
.h3tl-view { position: relative; flex: 3; background: #000; border-radius: 6px; overflow: hidden; }
.h3tl-view video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; visibility: hidden; }
.h3tl-slate { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #f3c57d; background: repeating-linear-gradient(45deg, #e8a33d22 0 10px, #e8a33d0c 10px 20px); }
.h3tl-info { flex: 2; background: #282a2f; border-radius: 6px; padding: 14px 16px; overflow: auto; }
.h3tl-info dl { display: grid; grid-template-columns: max-content 1fr; gap: 7px 18px; margin: 10px 0 14px; align-items: center; }
.h3tl-info dt { color: #a3a7b0; }
.h3tl-info dd { margin: 0; }
.h3tl-dim { color: #a3a7b0; }
.h3tl-tracks { display: flex; margin-top: 12px; }
.h3tl-names { flex: none; width: 66px; padding-top: 34px; color: #b9bcc4; }
.h3tl-names div { display: flex; align-items: center; }
.h3tl-scroll { flex: 1; min-width: 0; overflow-x: auto; padding: 0 12px 6px; background: #17181b; border-radius: 6px; }
.h3tl-track { position: relative; user-select: none; touch-action: none; }
.h3tl-ruler { position: absolute; left: 0; right: 0; top: 0; height: 28px; cursor: ew-resize; }
.h3tl-tick { position: absolute; bottom: 0; height: 9px; border-left: 1px solid #6a6e78; pointer-events: none; }
.h3tl-tick.h3tl-big { height: 100%; padding-left: 4px; font-size: 12px; color: #b9bcc4; }
.h3tl-lane { position: absolute; left: 0; right: 0; background: #ffffff0a; border-radius: 5px; }
.h3tl-clip, .h3tl-gap { position: absolute; border-radius: 5px; overflow: hidden; white-space: nowrap; }
.h3tl-clip { background: #245a50; border: 2px solid #4fb8a0; cursor: grab; }
.h3tl-clip canvas { position: absolute; left: 0; top: 22px; pointer-events: none; }
.h3tl-clip span { position: absolute; left: 10px; top: 1px; font-size: 13px; pointer-events: none; }
.h3tl-under { position: absolute; top: 0; bottom: 0; background: #17181bc8; pointer-events: none; }
.h3tl-edge { position: absolute; top: 0; bottom: 0; width: 9px; background: #4fb8a0; cursor: ew-resize; }
.h3tl-gap { border: 2px dashed #e8a33d; color: #f3c57d; cursor: pointer; display: flex; flex-direction: column; align-items: center; justify-content: center; background: repeating-linear-gradient(45deg, #e8a33d22 0 10px, #e8a33d0c 10px 20px); font-size: 13px; }
.h3tl-sel { border-color: #fff; }
.h3tl-head { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: #fff; pointer-events: none; }
.h3tl-head::before { content: ""; position: absolute; left: -6px; border: 7px solid transparent; border-top-color: #fff; }
.h3tl-notes { min-height: 22px; margin-top: 9px; color: #f3c57d; }
.h3tl-sum { color: #b9bcc4; font: 12px/1.4 system-ui, sans-serif; padding: 2px 10px; }
`;

function el(tag, props = {}, ...children) {
    const { style, ...rest } = props;
    const e = Object.assign(document.createElement(tag), rest);
    if (style) Object.assign(e.style, style);
    e.append(...children);
    return e;
}

const seconds = (f) => `${(f / M.FPS).toFixed(1)} s`;
const fileUrl = (v, name) => api.apiURL(`/view?${new URLSearchParams({ filename: name, subfolder: v.subfolder, type: "temp" })}`);

// ---------------------------------------------------------------------------------------------- reading the videos

// the links to the node's videos, and everything they come from
async function videoLinks(node) {
    const prompt = await app.graphToPrompt();
    const id = String(node.id);
    // a node inside a subgraph is listed as "subgraph:node"
    const entry = Object.entries(prompt.output).find(
        ([k, v]) => v.class_type === NODE && (k === id || k.endsWith(`:${id}`)))?.[1];
    if (!entry) throw new Error("The node is bypassed or muted. Turn it on first.");
    const links = Object.fromEntries(Object.entries(entry.inputs).filter(
        ([k, v]) => /(?:^|\.)(?:video|audio)_\d+$/.test(k) && Array.isArray(v)));
    if (!Object.keys(links).some((k) => /video_\d+$/.test(k))) throw new Error("Connect a video to video_1 first.");
    const sources = {};
    const walk = (inputs) => {
        for (const v of Object.values(inputs ?? {})) {
            if (!Array.isArray(v) || sources[v[0]] || !prompt.output[v[0]]) continue;
            const { class_type, inputs: more } = prompt.output[v[0]];
            sources[v[0]] = { class_type, inputs: more };
            walk(more);
        }
    };
    walk(links);
    return { prompt, links, signature: JSON.stringify([links, sources]) };
}

// Sent straight to ComfyUI and not with api.queuePrompt: other custom nodes replace that function, and some of them lose
// partial_execution_targets, which makes the whole workflow run.
async function queueOnly(prompt, target) {
    const r = await fetch(api.apiURL("/prompt"), {
        method: "POST",
        headers: { "Content-Type": "application/json", "Comfy-User": api.user ?? "" },
        body: JSON.stringify({
            client_id: api.clientId ?? "", prompt: prompt.output, partial_execution_targets: [target], front: true,
            extra_data: { extra_pnginfo: { workflow: prompt.workflow } },
        }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
        const errs = Object.values(d.node_errors ?? {}).flatMap((n) => n.errors ?? []);
        throw new Error(errs.map((x) => `${x.message}: ${x.details}`).join("\n") || d.error?.message || `ComfyUI answered ${r.status}`);
    }
    return d.prompt_id;
}

async function readVideos({ prompt, links }, onQueued) {
    const reader = `h3_timeline_read_${Date.now()}`;
    prompt.output[reader] = { class_type: READER, inputs: links, _meta: { title: "Video Regenerate/Extend: read videos" } };
    let stop;
    const done = new Promise((resolve, reject) => {
        let promptId = null;
        const early = [];
        const on = {
            executed: (d) => d.node === reader && resolve(d.output.h3_timeline),
            execution_error: (d) => reject(new Error(`${d.node_type}: ${d.exception_message}`)),
            execution_interrupted: () => reject(new Error("Reading the videos was stopped.")),
        };
        const heard = {};
        for (const [name, act] of Object.entries(on)) {
            heard[name] = ({ detail }) => {
                if (name === "executed") act(detail);
                else if (promptId === null) early.push([act, detail]);
                else if (detail.prompt_id === promptId) act(detail);
            };
            api.addEventListener(name, heard[name]);
        }
        stop = () => Object.entries(heard).forEach(([n, f]) => api.removeEventListener(n, f));
        queueOnly(prompt, reader).then((queued) => {
            promptId = queued;
            onQueued();
            for (const [act, d] of early) if (d.prompt_id === promptId) act(d);
        }, reject);
    });
    try {
        return await done;
    } finally {
        stop();
    }
}

// ----------------------------------------------------------------------------------------------- the editor window

class Editor {
    // onChange(json) after every edit; onClose() at the end; onReload() to read the videos again
    constructor(videos, saved, { onChange, onClose, onReload }) {
        this.videos = Object.fromEntries(videos.map((v) => [v.src, v]));
        this.frames = Object.fromEntries(videos.map((v) => [v.src, v.frames]));
        this.saved = saved;
        Object.assign(this, { onChange, onClose, onReload });
        this.undoList = [];
        this.pos = 0;
        this.zoom = 1;
        this.playing = false;
        this.message = "";
        const old = M.parse(saved);
        if (old) {
            const [st, changed] = M.fit(old, this.frames);
            this.state = st;
            if (changed) this.message = "The connected videos have changed, so the saved timeline was adjusted. Cancel keeps the old one.";
        } else {
            this.state = M.initial(this.frames);
        }
        this.selected = this.state.clips[0] ? { clip: this.state.clips[0].id } : null;
        this.build();
        this.render();
        this.seek(0);
    }

    build() {
        const button = (label, title, fn, cls = "") => el("button", { type: "button", textContent: label, title, className: cls, onclick: fn });
        this.media = {};
        this.slate = el("div", { className: "h3tl-slate", textContent: "This part will be regenerated" });
        this.view = el("div", { className: "h3tl-view" });
        for (const v of Object.values(this.videos)) {
            const m = el("video", { src: fileUrl(v, v.proxy), preload: "auto", playsInline: true });
            const sheet = el("img", { src: fileUrl(v, v.sheet), onload: () => this.render() });
            this.media[v.src] = { video: m, sheet };
            this.view.append(m);
        }
        this.view.append(this.slate);
        this.info = el("div", { className: "h3tl-info" });
        this.totalBox = el("input", { type: "number", step: 17, min: 22, title: "Length of the whole video in frames. It snaps to H3's lengths (17k+5)." });
        this.totalBox.onchange = () => this.edit((st) => M.setTotal(st, this.frames, Number(this.totalBox.value)));
        this.totalText = el("span", { className: "h3tl-dim" });
        this.saveBtn = button("Save", "Keep this timeline and close", () => this.save(), "h3tl-main");
        this.playBtn = button("Play", "Space", () => this.toggle());
        this.splitBtn = button("Split at playhead", "S", () => this.split());
        this.regenBtn = button("Regenerate this part", "Takes this part out of every track, so H3 makes it new", () => this.regenerate());
        this.undoBtn = button("Undo", "Ctrl+Z", () => this.undo());
        this.resetBtn = button("Reset", "Back to the whole input videos, each on its own track, one after another. Undo brings your cuts back.", () => this.reset());
        this.time = el("span", { className: "h3tl-dim" });
        const zoom = el("input", { type: "range", min: 1, max: 8, step: 0.25, value: 1, title: "Zoom" });
        zoom.oninput = () => { this.zoom = Number(zoom.value); this.render(); this.showHead(); };
        this.track = el("div", { className: "h3tl-track" });
        this.scroll = el("div", { className: "h3tl-scroll" }, this.track);
        // one track per video, the highest number on top; each is {src, top}
        const list = Object.keys(this.videos).map(Number).sort((a, b) => b - a);
        this.laneHeight = [156, 112, 92][Math.min(list.length, 3) - 1];
        this.lanes = list.map((src, i) => ({ src, top: 34 + i * (this.laneHeight + 5) }));
        this.track.style.height = `${39 + list.length * (this.laneHeight + 5)}px`;
        this.names = el("div", { className: "h3tl-names" }, ...list.map((src) =>
            el("div", { textContent: `Video ${src}`, style: { height: `${this.laneHeight}px`, marginBottom: "5px" } })));
        this.head = el("div", { className: "h3tl-head" });
        this.notes = el("div", { className: "h3tl-notes" });
        this.win = el("div", { className: "h3tl-win", tabIndex: -1 },
            el("div", { className: "h3tl-bar" }, el("b", { textContent: "Timeline editor" }), el("span", { className: "h3tl-sp" }),
                "Total", this.totalBox, this.totalText,
                button("Read videos again", "After a video file was replaced by another one with the same name", () => { this.save(); this.onReload(); }),
                button("Cancel", "Close, and go back to the timeline as it was when you opened it", () => this.cancel()), this.saveBtn),
            el("div", { className: "h3tl-mid" }, this.view, this.info),
            el("div", { className: "h3tl-bar" }, this.playBtn, this.splitBtn, this.regenBtn, this.undoBtn, this.resetBtn, this.time,
                el("span", { className: "h3tl-sp" }),
                el("span", { className: "h3tl-dim", textContent: "Clips snap to the 17-frame lines. Zoom" }), zoom),
            el("div", { className: "h3tl-tracks" }, this.names, this.scroll), this.notes);
        this.root = el("div", { className: "h3tl" }, this.win);
        this.root.setAttribute("role", "dialog");
        this.root.setAttribute("aria-label", "Timeline editor");
        // ComfyUI's own shortcuts must not run behind the window. Its undo listens before this one can stop it, and would
        // put back an older workflow while the editor is open, so it is switched off until the editor closes.
        this.tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
        if (this.tracker) this.tracker.undoRedo = async () => true;
        this.onKey = (e) => this.key(e);
        window.addEventListener("keydown", this.onKey, true);
        this.onResize = () => { this.render(); this.showHead(); };
        window.addEventListener("resize", this.onResize);
        document.body.append(this.root);
        this.win.focus();
    }

    close() {
        this.stop();
        if (this.tracker) delete this.tracker.undoRedo;     // back to the class's own
        window.removeEventListener("keydown", this.onKey, true);
        window.removeEventListener("resize", this.onResize);
        for (const { video } of Object.values(this.media)) {
            video.removeAttribute("src");
            video.load();
        }
        this.root.remove();
        this.onClose();
    }

    save() {
        this.changed();
        this.close();
    }

    cancel() {
        this.onChange(this.saved);
        this.close();
    }

    // nothing is lost when the page or ComfyUI closes before Save
    changed() {
        this.onChange(M.toJson(this.state));
    }

    key(e) {
        e.stopPropagation();
        const typing = e.target instanceof HTMLInputElement && e.target.type === "number";
        const k = e.key.toLowerCase();
        if (typing) return;
        if (k === " ") {
            if (e.target instanceof HTMLButtonElement) e.target.blur();
            this.toggle();
        } else if (k === "s" && !e.ctrlKey && !e.metaKey) this.split();
        else if (k === "delete" || k === "backspace") this.remove();
        else if (k === "z" && (e.ctrlKey || e.metaKey)) this.undo();
        else if (k === "arrowleft" || k === "arrowright") {
            this.stop();
            this.seek(this.pos + (k === "arrowleft" ? -1 : 1) * (e.shiftKey ? M.BLOCK : 1));
        } else if ((e.ctrlKey || e.metaKey) && (k === "s" || k === "enter")) { /* not ComfyUI's save or run */ } else return;
        e.preventDefault();
    }

    // ---- edits

    edit(fn) {
        this.stop();
        const before = M.clone(this.state);
        fn(this.state);
        if (M.toJson(before) !== M.toJson(this.state)) {
            this.undoList.push(before);
            this.changed();
        }
        this.message = "";
        this.render();
        this.seek(this.pos);
    }

    undo() {
        if (!this.undoList.length) return;
        this.stop();
        this.state = this.undoList.pop();
        this.changed();
        this.render();
        this.seek(this.pos);
    }

    reset() {
        this.edit((st) => {
            Object.assign(st, M.initial(this.frames));
            this.selected = { clip: st.clips[0].id };
            this.pos = 0;
        });
    }

    clip() {
        return this.state.clips.find((c) => c.id === this.selected?.clip);
    }

    gap() {
        return this.selected?.gap === undefined ? undefined : M.gaps(this.state).find((g) => g.start === this.selected.gap);
    }

    // what is used at frame f: a part of a clip, see M.flat
    used(f) {
        return M.clipAt(this.flat, f);
    }

    // the clip a split would cut: the selected one when the playhead is on it, otherwise the one that is seen
    toSplit() {
        const f = Math.floor(this.pos);
        const sel = this.clip();
        const c = sel && M.clipAt([sel], f) ? sel : this.state.clips.find((x) => x.id === this.used(f)?.id);
        return c && M.splitPoint(c, f) !== null ? c : null;
    }

    split() {
        const c = this.toSplit();
        if (!c) return;
        this.edit((st) => {
            const right = M.split(st, this.frames, c.id, this.pos);
            this.selected = { clip: right.id };
            this.pos = right.start;
        });
    }

    selectGapAt(st, f) {
        const g = M.gaps(st).find((x) => x.start <= f && x.end > f);
        this.selected = g ? { gap: g.start } : null;
    }

    regenerate() {
        const c = this.clip();
        if (!c) return;
        this.edit((st) => {
            M.regenerate(st, this.frames, c.id);
            this.selectGapAt(st, c.start + 5);
        });
    }

    // only this clip; a clip on a lower track shows in its place
    remove() {
        const c = this.clip();
        if (!c) return;
        this.edit((st) => {
            M.remove(st, this.frames, c.id);
            this.selectGapAt(st, c.start + 5);
        });
    }

    // ---- drawing

    render() {
        if (!this.root?.isConnected) return;
        const { state } = this;
        this.flat = M.flat(state);
        if (this.selected && !this.clip() && !this.gap()) this.selected = null;
        const width = Math.max(200, (this.scroll.clientWidth - 24) * this.zoom);
        this.px = width / state.total;
        this.track.style.width = `${width}px`;
        const ruler = el("div", { className: "h3tl-ruler", onpointerdown: (e) => this.scrub(e) });
        const every = M.BLOCK * Math.max(1, Math.ceil(46 / (M.BLOCK * this.px)));
        for (let f = 0; f < state.total; f += M.BLOCK) {
            const big = f % every === 0;
            ruler.append(el("div", { className: `h3tl-tick${big ? " h3tl-big" : ""}`, textContent: big ? f : "", style: { left: `${f * this.px}px` } }));
        }
        const lanes = this.lanes.map(({ top }) => el("div", { className: "h3tl-lane", style: { top: `${top}px`, height: `${this.laneHeight}px` } }));
        this.track.replaceChildren(ruler, ...lanes, ...M.gaps(state).map((g) => this.gapEl(g)), ...state.clips.map((c) => this.clipEl(c)), this.head);
        this.totalBox.value = state.total;
        this.totalText.textContent = `frames (${seconds(state.total)})`;
        this.undoBtn.disabled = !this.undoList.length;
        this.regenBtn.disabled = !this.clip();
        const notes = M.notes(state);
        this.notes.replaceChildren(...[this.message, ...notes].filter(Boolean).map((t) => el("div", { textContent: t })));
        this.renderInfo();
    }

    clipEl(c) {
        const w = c.len * this.px;
        const sel = c.id === this.selected?.clip;
        const { top } = this.lanes.find((l) => l.src === c.src);
        const e = el("div", { className: `h3tl-clip${sel ? " h3tl-sel" : ""}`, style: { left: `${c.start * this.px}px`, width: `${w}px`, top: `${top}px`, height: `${this.laneHeight}px` } },
            this.clipPicture(c, w), el("span", { textContent: `Video ${c.src}, ${c.len} frames` }));
        for (const h of this.covered(c)) {
            e.append(el("div", { className: "h3tl-under", style: { left: `${(h.start - c.start) * this.px}px`, width: `${(h.end - h.start) * this.px}px` } }));
        }
        for (const side of ["left", "right"]) {
            e.append(el("div", { className: "h3tl-edge", style: { [side]: 0 }, title: "Drag to trim", onpointerdown: (ev) => this.drag(ev, c, side) }));
        }
        e.onpointerdown = (ev) => this.drag(ev, c, "move");
        return e;
    }

    // the parts of a clip that a higher track covers
    covered(c) {
        const out = [];
        let at = c.start;
        for (const p of this.flat.filter((x) => x.id === c.id)) {
            if (p.start > at) out.push({ start: at, end: p.start });
            at = M.clipEnd(p);
        }
        // up to 5 frames at the end can give way to the clip that follows, which is nothing to show
        if (M.clipEnd(c) - at > 5) out.push({ start: at, end: M.clipEnd(c) });
        return out;
    }

    clipPicture(c, w) {
        const v = this.videos[c.src];
        const { sheet } = this.media[c.src];
        const t = v.thumbs;
        const ratio = window.devicePixelRatio || 1;
        const cw = Math.min(Math.ceil(w), 16000 / ratio);
        const ch = this.laneHeight - 26;
        const wave = Math.round(ch * 0.3);
        const th = ch - wave;
        const tw = t.width * th / t.height;
        const canvas = el("canvas", { width: Math.max(1, cw * ratio), height: ch * ratio, style: { width: `${cw}px`, height: `${ch}px` } });
        const g = canvas.getContext("2d");
        g.scale(ratio, ratio);
        if (sheet.complete && sheet.naturalWidth) {
            for (let x = 0; x < cw; x += tw) {
                const i = Math.round((c.in + x / this.px) / t.every);
                const n = Math.min(i, Math.ceil(v.frames / t.every) - 1);
                g.drawImage(sheet, (n % t.cols) * t.width, Math.floor(n / t.cols) * t.height, t.width, t.height, x, 0, tw, th);
            }
        }
        if (v.peaks) {
            g.fillStyle = "#4fb8a0";
            for (let x = 0; x < cw; x += 3) {
                const p = v.peaks[Math.min(v.frames - 1, Math.floor(c.in + x / this.px))] ?? 0;
                const h = Math.max(1, p * (wave - 6));
                g.fillRect(x, th + (wave - h) / 2, 2, h);
            }
        }
        return canvas;
    }

    gapEl(g) {
        const w = (g.end - g.start) * this.px;
        const e = el("div", { className: `h3tl-gap${g.start === this.selected?.gap ? " h3tl-sel" : ""}`, style: { left: `${g.start * this.px}px`, width: `${w}px`, top: "34px", height: `${this.lanes.length * (this.laneHeight + 5) - 5}px` } });
        if (w > 80) e.append(el("b", { textContent: "Regenerate" }), el("div", { textContent: `${g.end - g.start} frames` }), el("div", { textContent: seconds(g.end - g.start) }));
        e.onpointerdown = (ev) => {
            this.selected = { gap: g.start };
            this.render();
            this.scrub(ev);
        };
        return e;
    }

    renderInfo() {
        const c = this.clip();
        const g = this.gap();
        const rows = (list) => el("dl", {}, ...list.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, v)]));
        const button = (label, fn) => el("button", { type: "button", textContent: label, onclick: fn });
        const parts = [];
        if (c) {
            const v = this.videos[c.src];
            const first = el("input", { type: "number", min: 0, max: v.frames - c.len, value: c.in, title: "Which frame of the video this part starts with. The part stays where it is." });
            first.onchange = () => this.edit((st) => M.slip(st, this.frames, c.id, Number(first.value)));
            const hidden = this.covered(c).reduce((n, h) => n + h.end - h.start, 0);
            const several = this.lanes.length > 1;
            parts.push(el("b", { textContent: `Video ${c.src}: ${hidden === c.len ? "covered by a higher track, not used" : "kept"}` }), rows([
                ...(hidden && hidden < c.len ? [["Covered", `${hidden} frames, by a higher track`]] : []),
                ["Starts on timeline", `frame ${c.start} (${seconds(c.start)})`],
                ["Length", `${c.len} frames (${seconds(c.len)})`],
                ["First frame used", first],
                ["Last frame used", `${c.in + c.len - 1} of 0 to ${v.frames - 1}`],
                ["Sound", v.peaks ? "kept with the picture" : "none connected, so H3 makes it"],
            ]), el("div", { className: "h3tl-bar" }, button("Regenerate this part", () => this.regenerate()),
                ...(several ? [button("Remove from this track", () => this.remove())] : [])));
        } else if (g) {
            parts.push(el("b", { textContent: "Regenerated" }), rows([
                ["On the timeline", `frames ${g.start} to ${g.end - 1}`],
                ["Length", `${g.end - g.start} frames (${seconds(g.end - g.start)})`],
            ]), button("Remove this gap", () => this.edit((st) => M.closeGap(st, this.frames, g))),
            el("p", { className: "h3tl-dim", textContent: "To bring footage back, drag the edge of the clip next to it, or use Undo." }));
        } else {
            parts.push(el("p", { className: "h3tl-dim", textContent: "Click a clip or a gap on the timeline." }));
        }
        const add = el("div", { className: "h3tl-bar", style: { marginTop: "16px" } }, el("span", { className: "h3tl-dim", textContent: "Add whole, at the white line:" }));
        for (const src of Object.keys(this.videos).map(Number)) {
            add.append(button(`Video ${src}`, () => this.edit((st) => { this.selected = { clip: M.addVideo(st, this.frames, src, this.pos).id }; })));
        }
        this.info.replaceChildren(...parts, add);
    }

    // ---- pointer

    frameAt(e) {
        return (e.clientX - this.track.getBoundingClientRect().left) / this.px;
    }

    follow(onMove, onEnd) {
        const end = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", end);
            window.removeEventListener("pointercancel", end);
            onEnd?.();
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", end);
        window.addEventListener("pointercancel", end);
    }

    scrub(e) {
        if (e.button !== 0) return;
        e.preventDefault();
        this.stop();
        this.seek(this.frameAt(e));
        this.follow((ev) => this.seek(this.frameAt(ev)));
    }

    drag(e, c, how) {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        this.stop();
        this.selected = { clip: c.id };
        const before = M.clone(this.state);
        const from = this.frameAt(e);
        const fromX = e.clientX;
        const px = this.px;
        const fn = { move: M.move, left: M.trimLeft, right: M.trimRight }[how];
        const edge = how === "right" ? M.clipEnd(c) : c.start;
        let moved = false;
        this.render();
        this.follow((ev) => {
            if (!moved && Math.abs(ev.clientX - fromX) < 4) return;
            moved = true;
            // always from where the drag began, so passing over other clips changes nothing
            const st = M.clone(before);
            fn(st, this.frames, c.id, edge + (ev.clientX - fromX) / px);
            this.state = st;
            this.render();
            this.showHead();
        }, () => {
            if (M.toJson(before) !== M.toJson(this.state)) {
                this.undoList.push(before);
                this.message = "";
                this.changed();
            }
            if (!moved) this.seek(from);
            else this.seek(this.pos);
            this.render();
        });
    }

    // ---- playing

    show(src) {
        for (const [k, { video }] of Object.entries(this.media)) video.style.visibility = Number(k) === src ? "visible" : "hidden";
        this.slate.style.display = src === null ? "flex" : "none";
    }

    showHead() {
        this.head.style.left = `${this.pos * this.px}px`;
        const f = Math.floor(this.pos);
        this.time.textContent = `Frame ${f} (${seconds(f)})`;
        this.splitBtn.disabled = !this.toSplit();
    }

    seek(f) {
        this.pos = Math.max(0, Math.min(this.state.total - 1, Math.floor(f)));
        const c = this.used(this.pos);
        this.show(c ? c.src : null);
        // the middle of the frame, so rounding cannot show the one before it
        if (c) this.media[c.src].video.currentTime = (c.in + this.pos - c.start + 0.5) / M.FPS;
        this.showHead();
    }

    toggle() {
        if (this.playing) {
            this.stop();
            this.seek(this.pos);
            return;
        }
        if (this.pos >= this.state.total - 1) this.pos = 0;
        this.playing = true;
        this.playBtn.textContent = "Pause";
        this.on = null;
        this.last = performance.now();
        const step = (now) => {
            if (!this.playing) return;
            this.advance((now - this.last) / 1000);
            this.last = now;
            if (this.playing) this.raf = requestAnimationFrame(step);
        };
        this.raf = requestAnimationFrame(step);
    }

    // clips follow their video's own clock, so picture and sound stay together; gaps follow the wall clock
    advance(dt) {
        const c = this.used(this.pos);
        if (c?.start !== this.on?.start) {
            if (this.on) this.media[this.on.src].video.pause();
            this.on = c ?? null;
            this.show(c ? c.src : null);
            if (c) {
                const { video } = this.media[c.src];
                video.currentTime = (c.in + this.pos - c.start) / M.FPS + 0.001;
                video.play().catch(() => this.stop());
            }
        } else if (c) {
            const { video } = this.media[c.src];
            if (video.ended) this.pos = M.clipEnd(c);
            else if (!video.seeking) this.pos = Math.min(M.clipEnd(c), Math.max(this.pos, c.start + video.currentTime * M.FPS - c.in));
        } else {
            this.pos += dt * M.FPS;
            // do not jump over the start of the next clip
            const next = this.flat.find((x) => x.start > this.pos - dt * M.FPS);
            if (next && this.pos > next.start) this.pos = next.start;
        }
        if (this.pos >= this.state.total) {
            this.stop();
            this.seek(this.state.total - 1);
        } else {
            this.showHead();
        }
    }

    stop() {
        this.playing = false;
        cancelAnimationFrame(this.raf);
        if (this.on) this.media[this.on.src].video.pause();
        this.on = null;
        if (this.playBtn) this.playBtn.textContent = "Play";
    }
}

// -------------------------------------------------------------------------------------------------------- the node

const KEPT = "h3_timeline";     // a second copy of the timeline, in the node's properties

// the node with this id that is in the workflow now
function liveNode(node) {
    if (node.graph?.getNodeById?.(node.id) === node) return node;
    const search = (graph) => {
        for (const n of graph?._nodes ?? []) {
            if (n.comfyClass === NODE && String(n.id) === String(node.id)) return n;
            const inside = n.subgraph && search(n.subgraph);
            if (inside) return inside;
        }
        return null;
    };
    return search(app.rootGraph ?? app.graph);
}

function setup(node) {
    if (node.__h3Timeline) return;
    node.__h3Timeline = true;
    const widget = () => node.widgets?.find((w) => w.name === "timeline");
    if (!widget()) return;
    widget().hidden = true;
    let busy = false;
    let last = null;    // the videos as they were last read, and what they came from

    const text = el("div", { className: "h3tl-sum" });
    const show = (t) => { text.textContent = t ?? M.summary(widget().value); };

    const write = (json) => {
        // ComfyUI makes the node anew when it reloads the workflow; the old one is no longer saved with it
        const now = liveNode(node);
        if (now !== node && now?.__h3TimelineWrite) {
            now.__h3TimelineWrite(json);
            return;
        }
        widget().value = json;
        node.properties ??= {};
        node.properties[KEPT] = json;
        show();
        (node.graph ?? app.graph)?.setDirtyCanvas?.(true, true);
        // so ComfyUI marks the workflow as changed, and keeps it when the page is reloaded
        const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
        (tracker?.captureCanvasState ?? tracker?.checkState)?.call(tracker);
    };

    node.__h3TimelineWrite = write;

    const open = async (again = false) => {
        if (busy || document.querySelector(".h3tl")) return;
        busy = true;
        show("Reading the videos...");
        try {
            const source = await videoLinks(node);
            // the files are gone after ComfyUI has restarted
            const there = !again && last?.signature === source.signature &&
                (await fetch(fileUrl(last.videos[0], last.videos[0].proxy), { method: "HEAD" }).catch(() => null))?.ok;
            if (!there) {
                last = null;
                const videos = await readVideos(source, () => show("Reading the videos... If something is running, this waits for it."));
                last = { signature: source.signature, videos };
            }
            new Editor(last.videos, widget().value, { onChange: write, onClose: () => show(), onReload: () => open(true) });
            show();
        } catch (e) {
            console.error("Minimax H3 Video Regenerate/Extend:", e);
            show();
            app.extensionManager?.toast?.add?.({ severity: "error", summary: "Timeline editor", detail: e.message, life: 10000 });
        } finally {
            busy = false;
        }
    };
    const button = node.addWidget("button", "Open timeline editor", null, () => open(), { serialize: false });
    button.serialize = false;
    const sum = node.addDOMWidget("timeline_summary", "h3_timeline_summary", text, { serialize: false, getMinHeight: () => 24, getMaxHeight: () => 24 });
    sum.serialize = false;

    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const r = onConfigure?.apply(this, args);
        setTimeout(() => {
            if (!M.parse(widget().value) && M.parse(node.properties?.[KEPT])) widget().value = node.properties[KEPT];
            show();
        }, 0);
        return r;
    };
    show();
    node.setSize([Math.max(node.size?.[0] ?? 0, 340), node.computeSize()[1]]);
}

app.registerExtension({
    name: "mo-akkakk.MiniMaxH3.TimelineEditor",
    init() {
        document.head.append(el("style", { textContent: CSS }));
    },
    async nodeCreated(node) {
        if (node.comfyClass === NODE) setup(node);
    },
});
