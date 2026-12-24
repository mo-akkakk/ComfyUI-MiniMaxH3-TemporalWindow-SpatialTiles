// Minimax H3 Extend Video (mo-akkakk): settings for the extra clips.
// - position_N is shown when video_N is connected; frame_idx_N when video_N is connected and position_N is custom.
// - These settings belong to their connection: when a clip is disconnected, ComfyUI moves the clips below it up one
//   slot, and their settings move up with them.
// Widgets are only hidden, never removed or reordered, so saved workflows keep their values.
// (Clip 1's frame_idx is shown/hidden by tile_mode_ui.js.)
import { app } from "../../scripts/app.js";

const NODE = "MiniMaxH3ExtendVideo";
const SLOT = /^(?:videos\.)?video_(\d+)$/;
const WIDGET = /^(?:position|frame_idx)_(\d+)$/;
const names = (i) => [`position_${i}`, `frame_idx_${i}`];

function setup(node) {
    if (node.__h3ExtendUi) return;
    node.__h3ExtendUi = true;
    const byLink = new Map(); // link id -> [position, frame_idx] of the clip on that link

    const find = (name) => node.widgets?.find((w) => w.name === name);
    const links = () => {
        const out = [];
        for (const inp of node.inputs ?? []) {
            const m = SLOT.exec(inp.name);
            if (m && inp.link != null) out.push([Number(m[1]), inp.link]);
        }
        return out;
    };
    const remember = () => {
        const live = new Set();
        for (const [i, l] of links()) {
            live.add(l);
            byLink.set(l, names(i).map((n) => find(n)?.value));
        }
        for (const l of [...byLink.keys()]) if (!live.has(l)) byLink.delete(l);
    };

    const apply = () => {
        const used = new Set();
        for (const [i, l] of links()) {
            used.add(i);
            if (!byLink.has(l)) continue;
            names(i).forEach((n, k) => {
                const w = find(n);
                const v = byLink.get(l)[k];
                if (w && v !== undefined && w.value !== v) w.value = v;
            });
        }
        remember();
        let changed = false;
        for (const w of node.widgets ?? []) {
            const m = WIDGET.exec(w.name);
            if (!m) continue;
            const i = Number(m[1]);
            let hide = !used.has(i);
            if (!hide && w.name.startsWith("frame_idx_")) hide = find(`position_${i}`)?.value !== "custom";
            if (w.hidden !== hide) {
                w.hidden = hide;
                changed = true;
            }
        }
        if (changed) {
            const size = node.computeSize();
            node.setSize([Math.max(node.size?.[0] ?? 0, size[0]), size[1]]);
        }
        (node.graph ?? app.graph)?.setDirtyCanvas?.(true, true);
    };

    for (const w of node.widgets ?? []) {
        if (!WIDGET.test(w.name)) continue;
        const cb = w.callback;
        w.callback = function (...args) {
            const r = cb?.apply(this, args);
            remember();
            apply();
            return r;
        };
    }
    const onConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const r = onConnectionsChange?.apply(this, args);
        setTimeout(apply, 0);
        return r;
    };
    // saved workflows restore links and widget values after the node is created
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const r = onConfigure?.apply(this, args);
        byLink.clear();
        setTimeout(() => { remember(); apply(); }, 0);
        return r;
    };
    apply();
}

app.registerExtension({
    name: "mo-akkakk.MiniMaxH3.ExtendVideoUI",
    async nodeCreated(node) {
        if (node.comfyClass === NODE) setup(node);
    },
});
