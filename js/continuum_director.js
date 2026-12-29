import { app } from "../../scripts/app.js";

const NODE_TYPE = "MieTelaContinuumDirector";
const H3_FPS = 24;
const SEP_RE = /^\s*(?:---+|\*\*\*+)\s*$/;
const HEADER_RE = /^\s*\[(?:chunk|shot)\s*\d*([^\]]*)\]\s*$/i;
const DIR_RE = /([a-z_]+)\s*=\s*([^\s,\]]+)/gi;

let instanceCounter = 0;

const MANAGED_WIDGETS = [
    "mode",
    "sequence_prompt",
    "width",
    "height",
    "chunk_seconds",
    "chunk_count",
    "history_frames",
    "continuation_mode",
    "sampler",
    "steps",
    "denoise",
    "base_seed",
    "control_after_generate",
    "drift_control",
    "anchor_strength",
    "run_id",
    "cache_mode",
    "retake_chunk",
    "decode_mode",
    "video_seam",
    "audio_seam",
    "shared_prompt",
    "scheduler",
    "video_shift",
    "audio_shift",
];

function loadCss() {
    if (document.querySelector("link[data-tela-director-css]")) return;
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.dataset.telaDirectorCss = "1";
    link.href = new URL("./continuum_director.css", import.meta.url).href;
    document.head.append(link);
}

function snapH3Frames(seconds) {
    const raw = Math.max(5, Math.round(Number(seconds || 5) * H3_FPS));
    return raw + (((5 - (raw % 17)) % 17) + 17) % 17;
}

function newChunkId() {
    const rnd = Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, "0");
    return `c_${rnd}`;
}

function formatTimecode(seconds) {
    const clamped = Math.max(0, Number(seconds) || 0);
    const totalFrames = Math.round(clamped * H3_FPS);
    const ff = totalFrames % H3_FPS;
    const totalSec = Math.floor(totalFrames / H3_FPS);
    const ss = totalSec % 60;
    const mm = Math.floor(totalSec / 60);
    return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}:${String(ff).padStart(2, "0")}`;
}

function formatRulerTime(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    const mm = Math.floor(s / 60);
    const ss = s % 60;
    return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

function formatClockTime(epochSec) {
    if (!epochSec) return "";
    const d = new Date(Number(epochSec) * 1000);
    if (Number.isNaN(d.getTime())) return "";
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function parseDirectives(raw) {
    const out = {};
    const text = (raw || "").trim();
    if (!text) return out;
    if (/\bcut\b/i.test(text) && !/\bcut\s*=/i.test(text)) out.cut = true;
    if (/\bsilent\b/i.test(text) && !/\bsilent\s*=/i.test(text)) out.silent = true;
    if (/\block\b/i.test(text) && !/\block\s*=/i.test(text)) out.lock = true;
    DIR_RE.lastIndex = 0;
    let match;
    while ((match = DIR_RE.exec(text)) !== null) {
        const k = match[1].toLowerCase();
        const v = match[2];
        if (k === "cut" || k === "anchor_reset") {
            out[k] = ["1", "true", "yes", "on"].includes(v.toLowerCase());
        } else if (k === "lock" || k === "locked") {
            out.lock = ["1", "true", "yes", "on"].includes(v.toLowerCase());
        } else if (k === "silent") {
            if (["1", "true", "yes", "on"].includes(v.toLowerCase())) out.silent = true;
        } else if (k === "mode" || k === "continuation_mode") {
            out.mode = v;
        } else if (k === "history" || k === "history_frames") {
            out.history = v;
        } else if (k === "voice" || k === "speaker" || k === "speakers") {
            out.speaker = v;
        } else if (k === "mute_audio" || k === "dialogue") {
            out[k] = v;
        } else if (k === "seed" || k === "steps" || k === "frames" || k === "denoise" || k === "seconds") {
            out[k] = v;
        } else if (k === "first_frame" || k === "last_frame" || k === "clip" || k === "clip_role" || k === "id" || k === "take") {
            out[k] = v;
        } else {
            if (!out._extra) out._extra = {};
            out._extra[k] = v;
        }
    }
    return out;
}

function parseChunks(text) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const chunks = [];
    let directives = {};
    let body = [];

    const flush = () => {
        const prompt = body.join("\n").trim();
        if (prompt || Object.keys(directives).length > 0) {
            chunks.push({ directives: { ...directives }, prompt });
        }
    };

    for (const line of lines) {
        if (SEP_RE.test(line)) {
            flush();
            directives = {};
            body = [];
            continue;
        }
        const header = HEADER_RE.exec(line);
        if (header) {
            flush();
            directives = parseDirectives(header[1]);
            body = [];
            continue;
        }
        const stripped = line.trim();
        if (stripped.startsWith("[CUT]") || stripped.startsWith("[cut]")) {
            directives.cut = true;
            const rest = stripped.slice(5).trim();
            if (rest) body.push(rest);
            continue;
        }
        body.push(line);
    }
    flush();

    if (!chunks.length) {
        chunks.push({ directives: {}, prompt: "" });
    }
    chunks.forEach((c, i) => {
        if (!c.directives.id) {
            c.directives.id = `chunk_${String(i + 1).padStart(3, "0")}`;
        }
    });
    return chunks;
}

function serializeChunks(chunks) {
    return chunks.map((chunk, i) => {
        const parts = [`Chunk ${i + 1}`];
        const d = chunk.directives || {};
        if (d.id) parts.push(`id=${d.id}`);
        if (d.take) parts.push(`take=${d.take}`);
        if (d.lock) parts.push("lock");
        if (i > 0 && d.cut) parts.push("cut");
        if (d.silent) parts.push("silent");
        if (d.anchor_reset) parts.push("anchor_reset=true");
        if (d.mode) parts.push(`mode=${d.mode}`);
        if (d.seed !== undefined && d.seed !== "") parts.push(`seed=${d.seed}`);
        if (d.seconds !== undefined && d.seconds !== "") parts.push(`seconds=${d.seconds}`);
        if (d.frames !== undefined && d.frames !== "") parts.push(`frames=${d.frames}`);
        if (d.history !== undefined && d.history !== "") parts.push(`history=${d.history}`);
        if (d.steps !== undefined && d.steps !== "") parts.push(`steps=${d.steps}`);
        if (d.denoise !== undefined && d.denoise !== "") parts.push(`denoise=${d.denoise}`);
        if (d.speaker !== undefined && d.speaker !== "") parts.push(`speaker=${d.speaker}`);
        if (d.mute_audio !== undefined && d.mute_audio !== "") parts.push(`mute_audio=${d.mute_audio}`);
        if (d.dialogue !== undefined && d.dialogue !== "") parts.push(`dialogue=${d.dialogue}`);
        if (d.first_frame) parts.push(`first_frame=${d.first_frame}`);
        if (d.last_frame) parts.push(`last_frame=${d.last_frame}`);
        if (d.clip) {
            parts.push(`clip=${d.clip}`);
            parts.push(`clip_role=${d.clip_role === "continue" ? "continue" : "cut"}`);
        }
        if (d._extra) {
            for (const [k, v] of Object.entries(d._extra)) {
                if (v !== undefined && v !== "") parts.push(`${k}=${v}`);
            }
        }
        const body = (chunk.prompt || "").trim();
        return body ? `[${parts.join(" ")}]\n${body}` : `[${parts.join(" ")}]`;
    }).join("\n---\n");
}

function countOverrides(chunk, isFirst) {
    const d = chunk?.directives || {};
    let n = 0;
    if (d.seconds !== undefined && d.seconds !== "") n += 1;
    else if (d.frames !== undefined && d.frames !== "") n += 1;
    if (d.seed !== undefined && d.seed !== "") n += 1;
    if (d.mode) n += 1;
    if (!isFirst && !d.cut && d.history !== undefined && d.history !== "") n += 1;
    if (d.steps !== undefined && d.steps !== "") n += 1;
    if (d.denoise !== undefined && d.denoise !== "") n += 1;
    if (d.speaker) n += 1;
    if (d.mute_audio) n += 1;
    if (d.silent) n += 1;
    if (d.anchor_reset) n += 1;
    if (d.lock) n += 1;
    return n;
}

function mediaViewUrl(relPath) {
    if (!relPath) return "";
    const normalized = String(relPath).replace(/\\/g, "/");
    const slash = normalized.lastIndexOf("/");
    const subfolder = slash >= 0 ? normalized.slice(0, slash) : "";
    const filename = slash >= 0 ? normalized.slice(slash + 1) : normalized;
    const params = new URLSearchParams({ filename, type: "input" });
    if (subfolder) params.set("subfolder", subfolder);
    return `/view?${params.toString()}`;
}

function mediaShortName(relPath) {
    if (!relPath) return "";
    const normalized = String(relPath).replace(/\\/g, "/");
    const slash = normalized.lastIndexOf("/");
    return slash >= 0 ? normalized.slice(slash + 1) : normalized;
}

function classifyMediaFile(file) {
    const type = (file?.type || "").toLowerCase();
    const name = (file?.name || "").toLowerCase();
    if (type.startsWith("image/") || /\.(png|jpe?g|webp|bmp)$/.test(name)) return "image";
    if (type.startsWith("video/") || /\.(mp4|mov|webm|mkv|avi)$/.test(name)) return "video";
    return null;
}

async function uploadContinuumMedia(file) {
    const body = new FormData();
    body.append("file", file, file.name || "upload");
    const resp = await fetch("/mie/tela/continuum-upload", { method: "POST", body });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || !data?.name) {
        throw new Error(data?.error || `Upload failed (${resp.status})`);
    }
    return data;
}

async function fetchTimelineManifest(runId) {
    if (!runId) return null;
    const resp = await fetch(`/mie/tela/continuum-timeline?run_id=${encodeURIComponent(runId)}`);
    if (!resp.ok) return null;
    return resp.json().catch(() => null);
}

async function postTimelineAction(payload) {
    const resp = await fetch("/mie/tela/continuum-timeline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data?.error || `Timeline action failed (${resp.status})`);
    return data;
}

function hideWidget(widget) {
    if (!widget || widget.__telaHidden) return;
    widget.__telaHidden = true;
    widget.__telaOrigType = widget.type;
    widget.__telaOrigComputeSize = widget.computeSize;
    widget.hidden = true;
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    if (widget.inputEl) widget.inputEl.style.display = "none";
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function isInputLinked(node, name) {
    return !!node.inputs?.some((p) => p.name === name && p.link != null);
}

function el(tag, className, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text !== undefined) e.textContent = text;
    return e;
}

function makeField(label, input, hintText = "") {
    const wrap = el("label", "tela-director-field");
    const row = el("span", "tela-director-field-label");
    row.append(el("span", "", label));
    const hint = el("span", "tela-director-field-hint", hintText);
    row.append(hint);
    wrap.append(row, input);
    return { wrap, hint };
}

function populateSelect(selectEl, values, fallbackValues = []) {
    selectEl.replaceChildren();
    const list = Array.isArray(values) && values.length ? values : fallbackValues;
    for (const item of list) {
        const [val, label] = Array.isArray(item) ? item : [String(item), String(item)];
        const opt = el("option", "", label);
        opt.value = val;
        selectEl.append(opt);
    }
}

function installToolbarRovingFallback(bar) {
    if ("focusGroup" in HTMLElement.prototype) return;
    const getItems = () => Array.from(bar.querySelectorAll("button, input[type='range']"));
    const init = () => {
        const items = getItems();
        items.forEach((b, i) => { b.tabIndex = i === 0 ? 0 : -1; });
    };
    init();
    bar.addEventListener("focusin", ({ target }) => {
        const items = getItems();
        if (items.includes(target)) {
            items.forEach((b) => { b.tabIndex = b === target ? 0 : -1; });
        }
    });
    bar.addEventListener("keydown", (event) => {
        const items = getItems();
        const cur = items.indexOf(document.activeElement);
        if (cur < 0) return;
        const rtl = getComputedStyle(bar).direction === "rtl";
        let next = -1;
        if (event.key === "ArrowRight") next = (cur + (rtl ? -1 : 1) + items.length) % items.length;
        else if (event.key === "ArrowLeft") next = (cur + (rtl ? 1 : -1) + items.length) % items.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = items.length - 1;
        if (next >= 0) {
            event.preventDefault();
            items[next].focus();
        }
    });
}

function attachDirectorUI(node) {
    if (node.__telaDirectorUI) return;
    loadCss();

    const widgets = Object.fromEntries(MANAGED_WIDGETS.map((name) => [name, findWidget(node, name)]));
    const seqW = widgets.sequence_prompt;
    if (!seqW) return;

    for (const name of MANAGED_WIDGETS) {
        if (widgets[name]) hideWidget(widgets[name]);
    }

    const uid = `td-${++instanceCounter}`;
    const root = el("div", "tela-director");
    const srStatus = el("p", "tela-director-sr-status");
    srStatus.setAttribute("role", "status");

    // --- Header ---
    const top = el("div", "tela-director-top");
    const titleGroup = el("div", "tela-director-title-group");
    const title = el("div", "tela-director-title", "Continuum Director");
    const modeChip = el("span", "tela-director-chip", widgets.mode?.value || "Ref2VA");
    const audioChip = el("span", "tela-director-chip is-audio", "Driving Audio");
    audioChip.hidden = true;
    titleGroup.append(title, modeChip, audioChip);
    const meta = el("div", "tela-director-meta");
    top.append(titleGroup, meta);

    // --- Tabs ---
    const tablist = el("div", "tela-director-tabs");
    tablist.setAttribute("role", "tablist");
    tablist.setAttribute("aria-label", "Continuum Director sections");

    const panelsWrap = el("div", "tela-director-panels");
    const tabEntries = [];

    const makeTab = (key, label, hasBadge = false) => {
        const tabId = `${uid}-tab-${key}`;
        const btn = el("button", "tela-director-tab");
        btn.type = "button";
        btn.id = tabId;
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", "false");
        btn.tabIndex = -1;
        btn.append(el("span", "", label));
        let badge = null;
        if (hasBadge) {
            badge = el("span", "tela-director-tab-badge", "");
            btn.append(badge);
        }

        const panel = el("div", "tela-director-panel");
        panel.setAttribute("role", "tabpanel");
        panel.setAttribute("aria-labelledby", tabId);
        panel.hidden = "until-found";
        const inner = el("div", "tela-director-panel-inner");
        panel.append(inner);

        const entry = { key, btn, panel, inner, badge };
        tabEntries.push(entry);
        tablist.append(btn);
        panelsWrap.append(panel);

        btn.addEventListener("click", () => selectTab(key, false));
        panel.addEventListener("beforematch", () => selectTab(key, false));
        return entry;
    };

    const storyboardTab = makeTab("storyboard", "Timeline", true);
    const generationTab = makeTab("generation", "Generation");
    const outputTab = makeTab("output", "Cache & Output");

    let activeTab = "storyboard";
    const selectTab = (key, moveFocus = false) => {
        activeTab = key;
        for (const entry of tabEntries) {
            const isSel = entry.key === key;
            entry.btn.setAttribute("aria-selected", String(isSel));
            entry.btn.tabIndex = isSel ? 0 : -1;
            entry.panel.hidden = isSel ? false : "until-found";
            if (isSel && moveFocus) entry.btn.focus();
        }
    };

    tablist.addEventListener("keydown", (event) => {
        const idx = tabEntries.findIndex((t) => t.key === activeTab);
        if (idx < 0) return;
        let next = -1;
        if (event.key === "ArrowRight") next = (idx + 1) % tabEntries.length;
        else if (event.key === "ArrowLeft") next = (idx - 1 + tabEntries.length) % tabEntries.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = tabEntries.length - 1;
        if (next >= 0) {
            event.preventDefault();
            selectTab(tabEntries[next].key, true);
        }
    });
    selectTab("storyboard", false);

    // =========================================================================
    // TAB 1: NLE TIMELINE + PROGRAM MONITOR + INSPECTOR
    // =========================================================================
    // 1) Program Monitor
    const monitor = el("div", "tela-monitor");
    const monitorStage = el("div", "tela-monitor-stage");
    monitorStage.tabIndex = 0;
    const monitorVideo = el("video", "tela-monitor-video");
    monitorVideo.playsInline = true;
    monitorVideo.preload = "metadata";
    monitorVideo.hidden = true;
    const monitorImg = el("img", "tela-monitor-img");
    monitorImg.alt = "Clip frame preview";
    monitorImg.hidden = true;
    const monitorSlate = el("div", "tela-monitor-slate");
    const monitorSlateTitle = el("div", "tela-monitor-slate-title", "Not rendered yet");
    const monitorSlatePrompt = el("div", "tela-monitor-slate-prompt", "");
    monitorSlate.append(monitorSlateTitle, monitorSlatePrompt);

    const monitorOverlay = el("div", "tela-monitor-overlay");
    const monitorClipPill = el("span", "tela-monitor-pill", "Clip #1");
    const monitorTakePill = el("span", "tela-monitor-pill", "Pending");
    monitorOverlay.append(monitorClipPill, monitorTakePill);
    monitorStage.append(monitorVideo, monitorImg, monitorSlate, monitorOverlay);

    const transportBar = el("div", "tela-monitor-transport");
    transportBar.setAttribute("role", "toolbar");
    transportBar.setAttribute("focusgroup", "toolbar wrap");
    transportBar.setAttribute("aria-label", "Monitor playback transport");

    const tPlayGroup = el("div", "tela-toolbar-group");
    tPlayGroup.setAttribute("role", "group");
    tPlayGroup.setAttribute("aria-label", "Playback controls");
    const tStartBtn = el("button", "tela-director-btn is-sm", "⏮");
    const tPrevFrameBtn = el("button", "tela-director-btn is-sm", "◀|");
    const tPlayBtn = el("button", "tela-director-btn is-sm", "▶");
    const tNextFrameBtn = el("button", "tela-director-btn is-sm", "|▶");
    const tNextClipBtn = el("button", "tela-director-btn is-sm", "⏭");
    for (const [b, lbl] of [
        [tStartBtn, "Jump to start"],
        [tPrevFrameBtn, "Previous frame"],
        [tPlayBtn, "Play or pause"],
        [tNextFrameBtn, "Next frame"],
        [tNextClipBtn, "Next clip"],
    ]) {
        b.type = "button";
        b.title = lbl;
        b.setAttribute("aria-label", lbl);
    }
    const monitorTc = el("span", "tela-monitor-tc");
    const monitorTcCur = el("span", "", "00:00:00");
    const monitorTcTot = el("span", "tela-monitor-tc-total", " / 00:00:00");
    monitorTc.append(monitorTcCur, monitorTcTot);
    tPlayGroup.append(tStartBtn, tPrevFrameBtn, tPlayBtn, tNextFrameBtn, tNextClipBtn, monitorTc);

    const tOptGroup = el("div", "tela-toolbar-group");
    tOptGroup.setAttribute("role", "group");
    tOptGroup.setAttribute("aria-label", "Monitor options");
    const tScopeBtn = el("button", "tela-director-btn is-sm", "Timeline");
    tScopeBtn.type = "button";
    tScopeBtn.setAttribute("aria-pressed", "true");
    tScopeBtn.title = "Toggle Timeline vs Selected Clip playback";
    const tMuteBtn = el("button", "tela-director-btn is-sm", "🔊");
    tMuteBtn.type = "button";
    tMuteBtn.setAttribute("aria-pressed", "false");
    tMuteBtn.title = "Mute preview audio";
    tMuteBtn.setAttribute("aria-label", "Mute preview audio");
    const tLoopBtn = el("button", "tela-director-btn is-sm", "↻");
    tLoopBtn.type = "button";
    tLoopBtn.setAttribute("aria-pressed", "false");
    tLoopBtn.title = "Loop playback";
    tLoopBtn.setAttribute("aria-label", "Loop playback");
    const tCollapseBtn = el("button", "tela-director-btn is-sm", "▾");
    tCollapseBtn.type = "button";
    tCollapseBtn.setAttribute("aria-pressed", "false");
    tCollapseBtn.title = "Collapse or expand preview monitor";
    tCollapseBtn.setAttribute("aria-label", "Collapse preview monitor");
    tOptGroup.append(tScopeBtn, tMuteBtn, tLoopBtn, tCollapseBtn);

    transportBar.append(tPlayGroup, tOptGroup);
    monitor.append(monitorStage, transportBar);
    installToolbarRovingFallback(transportBar);

    // 2) Timeline Toolbar
    const tlToolbar = el("div", "tela-toolbar");
    tlToolbar.setAttribute("role", "toolbar");
    tlToolbar.setAttribute("focusgroup", "toolbar wrap");
    tlToolbar.setAttribute("aria-label", "Timeline editing tools");

    const addGroup = el("div", "tela-toolbar-group");
    addGroup.setAttribute("role", "group");
    addGroup.setAttribute("aria-label", "Add clips");
    const addContBtn = el("button", "tela-director-btn is-sm", "+ Continue");
    const addCutBtn = el("button", "tela-director-btn is-sm", "+ Cut");
    const addMediaBtn = el("button", "tela-director-btn is-sm is-media", "+ Media");
    addContBtn.type = addCutBtn.type = addMediaBtn.type = "button";
    addMediaBtn.title = "Add image(s) for FL2VA or video clip(s)";
    addGroup.append(addContBtn, addCutBtn, addMediaBtn);

    const sep1 = el("span", "tela-toolbar-sep");
    sep1.setAttribute("role", "separator");
    sep1.setAttribute("aria-orientation", "vertical");

    const editGroup = el("div", "tela-toolbar-group");
    editGroup.setAttribute("role", "group");
    editGroup.setAttribute("aria-label", "Edit selected clip");
    const dupBtn = el("button", "tela-director-btn is-sm", "Dup");
    const moveLeftBtn = el("button", "tela-director-btn is-sm", "←");
    const moveRightBtn = el("button", "tela-director-btn is-sm", "→");
    const delBtn = el("button", "tela-director-btn is-sm is-danger", "Del");
    dupBtn.type = moveLeftBtn.type = moveRightBtn.type = delBtn.type = "button";
    dupBtn.title = "Duplicate selected clip";
    moveLeftBtn.title = "Move clip earlier";
    moveRightBtn.title = "Move clip later";
    delBtn.title = "Delete selected clip";
    moveLeftBtn.setAttribute("aria-label", "Move clip earlier");
    moveRightBtn.setAttribute("aria-label", "Move clip later");
    editGroup.append(dupBtn, moveLeftBtn, moveRightBtn, delBtn);

    const sep2 = el("span", "tela-toolbar-sep");
    sep2.setAttribute("role", "separator");
    sep2.setAttribute("aria-orientation", "vertical");

    const zoomGroup = el("div", "tela-toolbar-group");
    zoomGroup.setAttribute("role", "group");
    zoomGroup.setAttribute("aria-label", "Timeline zoom");
    const zoomOutBtn = el("button", "tela-director-btn is-sm", "−");
    const zoomSlider = el("input", "tela-zoom-range");
    zoomSlider.type = "range";
    zoomSlider.min = "20";
    zoomSlider.max = "140";
    zoomSlider.value = "44";
    zoomSlider.setAttribute("aria-label", "Timeline zoom level");
    const zoomInBtn = el("button", "tela-director-btn is-sm", "+");
    const zoomFitBtn = el("button", "tela-director-btn is-sm", "Fit");
    zoomOutBtn.type = zoomInBtn.type = zoomFitBtn.type = "button";
    zoomOutBtn.setAttribute("aria-label", "Zoom out timeline");
    zoomInBtn.setAttribute("aria-label", "Zoom in timeline");
    zoomGroup.append(zoomOutBtn, zoomSlider, zoomInBtn, zoomFitBtn);

    tlToolbar.append(addGroup, sep1, editGroup, sep2, zoomGroup);
    installToolbarRovingFallback(tlToolbar);

    // 3) Timestamped Multi-Track NLE Timeline
    const nle = el("div", "tela-nle");
    const nleHeaders = el("div", "tela-nle-headers");
    const nleCorner = el("div", "tela-nle-corner", "24fps");
    const nleV1Hdr = el("div", "tela-nle-track-hdr is-v1");
    nleV1Hdr.append(el("span", "", "V1"), el("span", "tela-nle-track-sub", "Video"));
    const nleA1Hdr = el("div", "tela-nle-track-hdr is-a1");
    nleA1Hdr.append(el("span", "", "A1"));
    nleHeaders.append(nleCorner, nleV1Hdr, nleA1Hdr);

    const tlViewport = el("div", "tela-tl-viewport");
    const tlCanvas = el("div", "tela-tl-canvas");
    const tlRuler = el("div", "tela-tl-ruler");
    tlRuler.title = "Click or drag to scrub playhead";
    const tlV1 = el("div", "tela-tl-v1");
    tlV1.setAttribute("aria-label", "Video track V1 — drop images or video clips here");
    const tlA1 = el("div", "tela-tl-a1");
    const tlPlayhead = el("div", "tela-tl-playhead");
    tlCanvas.append(tlRuler, tlV1, tlA1, tlPlayhead);
    tlViewport.append(tlCanvas);
    nle.append(nleHeaders, tlViewport);

    const hiddenFileInput = el("input");
    hiddenFileInput.type = "file";
    hiddenFileInput.hidden = true;
    hiddenFileInput.accept = "image/*,video/*";

    const uploadNotice = el("div", "tela-director-upload-notice");
    uploadNotice.hidden = true;

    // 4) Selected Clip Inspector
    const editor = el("div", "tela-director-card");
    const editorHead = el("div", "tela-director-card-head");
    const editorTitleWrap = el("div", "tela-director-card-title");
    const editorTitle = el("span", "", "Clip #1");
    const editorDur = el("span", "tela-director-subnote", "");
    editorTitleWrap.append(editorTitle, editorDur);

    const editorControls = el("div", "tela-director-btn-group");
    const cutToggleBtn = el("button", "tela-director-btn is-sm");
    const lockToggleBtn = el("button", "tela-director-btn is-sm", "🔓 Lock");
    cutToggleBtn.type = lockToggleBtn.type = "button";
    lockToggleBtn.setAttribute("aria-pressed", "false");
    lockToggleBtn.title = "Lock clip so it is never regenerated automatically";
    editorControls.append(cutToggleBtn, lockToggleBtn);
    editorHead.append(editorTitleWrap, editorControls);

    // Takes Bin (Separate Retake Files Switcher)
    const takesWrap = el("div", "tela-takes-wrap");
    const takesHead = el("div", "tela-takes-head");
    const takesTitle = el("span", "", "Saved Takes (0)");
    const takesHint = el("span", "tela-director-subnote", "Click any take to swap in without regenerating");
    takesHead.append(takesTitle, takesHint);
    const takesStrip = el("div", "tela-takes-strip");
    takesWrap.append(takesHead, takesStrip);

    // Inline Media & Preview Stage
    const mediaStage = el("div", "tela-media-stage");

    const promptInput = el("textarea", "tela-director-prompt");
    promptInput.placeholder = "Describe this clip's action, camera movement, and sound...";
    promptInput.setAttribute("aria-label", "Clip prompt");

    // Per-clip Overrides Disclosure (includes Audio Gating!)
    const ovrDetails = el("details", "tela-director-disclosure");
    const ovrSummary = el("summary");
    ovrSummary.append(el("span", "", "Clip Overrides & Audio Gating"));
    const ovrBadge = el("span", "tela-director-disclosure-badge");
    ovrBadge.hidden = true;
    ovrSummary.append(ovrBadge);
    const ovrBody = el("div", "tela-director-disclosure-body");

    const ovrGrid = el("div", "tela-director-grid");
    const secInput = el("input");
    secInput.type = "number"; secInput.min = "1"; secInput.max = "30"; secInput.step = "0.25";

    const seedInput = el("input");
    seedInput.type = "number";
    const seedRollBtn = el("button", "tela-director-btn is-sm", "🎲");
    seedRollBtn.type = "button";
    seedRollBtn.title = "Roll a new seed for this clip only";
    seedRollBtn.setAttribute("aria-label", "Roll a new seed for this clip only");
    const seedRow = el("div", "tela-director-input-row");
    seedRow.append(seedInput, seedRollBtn);

    const modeSelect = el("select");
    populateSelect(modeSelect, [
        ["", "default"],
        ["audio_video", "audio_video"],
        ["video_only", "video_only"],
        ["audio_only", "audio_only"],
    ]);

    const histInput = el("input");
    histInput.type = "number"; histInput.min = "5"; histInput.step = "17";

    const stepsInput = el("input");
    stepsInput.type = "number"; stepsInput.min = "1"; stepsInput.max = "100";

    const denoiseInput = el("input");
    denoiseInput.type = "number"; denoiseInput.min = "0"; denoiseInput.max = "1"; denoiseInput.step = "0.01";

    const speakerInput = el("input");
    speakerInput.type = "text"; speakerInput.placeholder = "alice|bob or none";

    const muteAudioInput = el("input");
    muteAudioInput.type = "text"; muteAudioInput.placeholder = "bob";

    const secField = makeField("Seconds", secInput);
    const seedField = makeField("Seed", seedRow);
    const modeField = makeField("Cont. Mode", modeSelect);
    const histField = makeField("History (f)", histInput);
    const stepsField = makeField("Steps", stepsInput);
    const denoiseField = makeField("Denoise", denoiseInput);
    const speakerField = makeField("Speakers", speakerInput);
    const muteAudioField = makeField("Mute Audio", muteAudioInput);

    ovrGrid.append(
        secField.wrap, seedField.wrap, modeField.wrap,
        histField.wrap, stepsField.wrap, denoiseField.wrap,
        speakerField.wrap, muteAudioField.wrap,
    );

    const ovrFooter = el("div", "tela-director-bar");
    const ovrChecks = el("div", "tela-director-btn-group");
    const silentLabel = el("label", "tela-director-checkbox");
    const silentCheck = el("input");
    silentCheck.type = "checkbox";
    silentLabel.append(silentCheck, el("span", "", "Silent (no speech)"));

    const anchorResetLabel = el("label", "tela-director-checkbox");
    const anchorResetCheck = el("input");
    anchorResetCheck.type = "checkbox";
    anchorResetLabel.append(anchorResetCheck, el("span", "", "Reset drift anchor"));
    ovrChecks.append(silentLabel, anchorResetLabel);

    const clearOvrBtn = el("button", "tela-director-btn is-sm", "Reset overrides");
    clearOvrBtn.type = "button";
    ovrFooter.append(ovrChecks, clearOvrBtn);

    ovrBody.append(ovrGrid, ovrFooter);
    ovrDetails.append(ovrSummary, ovrBody);
    editor.append(editorHead, takesWrap, mediaStage, promptInput, ovrDetails);

    // Shared Prompt & Raw sequence_prompt Disclosures
    const sharedDetails = el("details", "tela-director-disclosure");
    const sharedSummary = el("summary");
    sharedSummary.append(el("span", "", "Shared Prompt"));
    const sharedBadge = el("span", "tela-director-disclosure-badge", "Active");
    sharedBadge.hidden = true;
    sharedSummary.append(sharedBadge);
    const sharedBody = el("div", "tela-director-disclosure-body");
    const sharedArea = el("textarea", "tela-director-textarea");
    sharedArea.placeholder = "Optional style/camera prefix prepended to every clip...";
    sharedArea.setAttribute("aria-label", "Shared prompt");
    sharedBody.append(sharedArea);
    sharedDetails.append(sharedSummary, sharedBody);

    const rawDetails = el("details", "tela-director-disclosure");
    rawDetails.append(el("summary", "", "Raw sequence_prompt"));
    const rawBody = el("div", "tela-director-disclosure-body");
    const rawArea = el("textarea", "tela-director-textarea is-mono");
    rawArea.setAttribute("aria-label", "Raw sequence_prompt");
    rawBody.append(rawArea);
    rawDetails.append(rawBody);

    storyboardTab.inner.append(
        monitor, tlToolbar, nle, uploadNotice, hiddenFileInput, editor, sharedDetails, rawDetails,
    );

    // =========================================================================
    // TAB 2: GENERATION
    // =========================================================================
    const nativeBindings = [];
    const bindNative = (widgetName, inputEl, { type = "string", fieldWrap = null, hintEl = null, onAfter = null } = {}) => {
        const widget = widgets[widgetName];
        if (!widget) {
            if (fieldWrap) fieldWrap.hidden = true;
            return;
        }
        if (inputEl.tagName === "SELECT") {
            populateSelect(inputEl, widget.options?.values);
        }
        const readToUI = () => {
            const linked = isInputLinked(node, widgetName);
            inputEl.disabled = linked;
            if (fieldWrap) fieldWrap.classList.toggle("is-linked", linked);
            if (hintEl && linked) hintEl.textContent = "linked";
            if (document.activeElement !== inputEl) {
                inputEl.value = widget.value ?? "";
            }
        };
        const writeFromUI = () => {
            if (isInputLinked(node, widgetName)) return;
            syncingFromUI = true;
            let val = inputEl.value;
            if (type === "int") {
                const parsed = parseInt(val, 10);
                if (!Number.isNaN(parsed)) val = parsed;
            } else if (type === "float") {
                const parsed = parseFloat(val);
                if (!Number.isNaN(parsed)) val = parsed;
            }
            widget.value = val;
            widget.callback?.(val);
            node.setDirtyCanvas?.(true, true);
            syncingFromUI = false;
            onAfter?.(val);
        };
        const ev = inputEl.tagName === "SELECT" ? "change" : "input";
        inputEl.addEventListener(ev, writeFromUI);
        if (ev !== "change") inputEl.addEventListener("change", writeFromUI);

        const prevCb = widget.callback;
        widget.callback = function (...args) {
            const r = prevCb?.apply(this, args);
            if (!syncingFromUI) {
                readToUI();
                onAfter?.(widget.value);
            }
            return r;
        };
        nativeBindings.push({ widgetName, readToUI, hintEl });
    };

    const canvasCard = el("div", "tela-director-card");
    canvasCard.append(el("div", "tela-director-section-label", "Canvas & Timing"));
    const gModeSelect = el("select");
    const gWidthInput = el("input"); gWidthInput.type = "number"; gWidthInput.min = "64"; gWidthInput.max = "4096"; gWidthInput.step = "32";
    const gHeightInput = el("input"); gHeightInput.type = "number"; gHeightInput.min = "64"; gHeightInput.max = "4096"; gHeightInput.step = "32";
    const swapSizeBtn = el("button", "tela-director-btn is-sm", "⇄");
    swapSizeBtn.type = "button"; swapSizeBtn.title = "Swap width and height"; swapSizeBtn.setAttribute("aria-label", "Swap width and height");
    const gChunkSecInput = el("input"); gChunkSecInput.type = "number"; gChunkSecInput.min = "1"; gChunkSecInput.max = "30"; gChunkSecInput.step = "0.25";
    const gHistInput = el("input"); gHistInput.type = "number"; gHistInput.min = "5"; gHistInput.max = "4096"; gHistInput.step = "17";
    const gContModeSelect = el("select");
    const gChunkCountInput = el("input"); gChunkCountInput.type = "number"; gChunkCountInput.min = "0"; gChunkCountInput.max = "64";

    const gModeF = makeField("Mode", gModeSelect);
    const gWidthF = makeField("Width", gWidthInput);
    const gHeightF = makeField("Height", gHeightInput);
    const gChunkSecF = makeField("Chunk Sec", gChunkSecInput);
    const gHistF = makeField("History (f)", gHistInput);
    const gContModeF = makeField("Continuation", gContModeSelect);
    const gChunkCountF = makeField("Chunk Count", gChunkCountInput, "0=auto");

    const dimRow = el("div", "tela-director-inline-row");
    dimRow.append(gModeF.wrap, gWidthF.wrap, swapSizeBtn, gHeightF.wrap);
    const timingGrid = el("div", "tela-director-grid");
    timingGrid.append(gChunkSecF.wrap, gHistF.wrap, gContModeF.wrap);
    const countGrid = el("div", "tela-director-grid is-2col");
    countGrid.append(gChunkCountF.wrap);
    canvasCard.append(dimRow, timingGrid, countGrid);

    const sampleCard = el("div", "tela-director-card");
    sampleCard.append(el("div", "tela-director-section-label", "Sampling & Drift"));
    const gSamplerSelect = el("select");
    const gStepsInput = el("input"); gStepsInput.type = "number"; gStepsInput.min = "1"; gStepsInput.max = "100";
    const gDenoiseInput = el("input"); gDenoiseInput.type = "number"; gDenoiseInput.min = "0"; gDenoiseInput.max = "1"; gDenoiseInput.step = "0.01";
    const gSeedInput = el("input"); gSeedInput.type = "number"; gSeedInput.min = "0";
    const gAfterGenSelect = el("select");
    const gDriftSelect = el("select");
    const gAnchorStrInput = el("input"); gAnchorStrInput.type = "number"; gAnchorStrInput.min = "0"; gAnchorStrInput.max = "1"; gAnchorStrInput.step = "0.05";

    const gSamplerF = makeField("Sampler", gSamplerSelect);
    const gStepsF = makeField("Steps", gStepsInput);
    const gDenoiseF = makeField("Denoise", gDenoiseInput);
    const gSeedF = makeField("Base Seed", gSeedInput);
    const gAfterGenF = makeField("After Run", gAfterGenSelect);
    const gDriftF = makeField("Drift Control", gDriftSelect);
    const gAnchorStrF = makeField("Anchor Str.", gAnchorStrInput);

    const sampleGrid1 = el("div", "tela-director-grid");
    sampleGrid1.append(gSamplerF.wrap, gStepsF.wrap, gDenoiseF.wrap);
    const sampleGrid2 = el("div", "tela-director-grid is-2col");
    sampleGrid2.append(gSeedF.wrap, gAfterGenF.wrap, gDriftF.wrap, gAnchorStrF.wrap);
    sampleCard.append(sampleGrid1, sampleGrid2);

    const advDetails = el("details", "tela-director-disclosure");
    advDetails.append(el("summary", "", "Advanced Sampling"));
    const advBody = el("div", "tela-director-disclosure-body");
    const advGrid = el("div", "tela-director-grid");
    const gSchedSelect = el("select");
    const gVShiftInput = el("input"); gVShiftInput.type = "number"; gVShiftInput.min = "1"; gVShiftInput.max = "24"; gVShiftInput.step = "0.1";
    const gAShiftInput = el("input"); gAShiftInput.type = "number"; gAShiftInput.min = "0.1"; gAShiftInput.max = "24"; gAShiftInput.step = "0.1";
    const gSchedF = makeField("Scheduler", gSchedSelect);
    const gVShiftF = makeField("Video Shift", gVShiftInput);
    const gAShiftF = makeField("Audio Shift", gAShiftInput);
    advGrid.append(gSchedF.wrap, gVShiftF.wrap, gAShiftF.wrap);
    advBody.append(advGrid);
    advDetails.append(advBody);
    generationTab.inner.append(canvasCard, sampleCard, advDetails);

    // =========================================================================
    // TAB 3: CACHE & OUTPUT
    // =========================================================================
    const cacheCard = el("div", "tela-director-card");
    cacheCard.append(el("div", "tela-director-section-label", "Take Archive & Run ID"));
    const gRunIdInput = el("input"); gRunIdInput.type = "text"; gRunIdInput.placeholder = "refmod_continuum";
    const gCacheModeSelect = el("select");
    const gRetakeInput = el("input"); gRetakeInput.type = "number"; gRetakeInput.min = "1"; gRetakeInput.max = "64";
    const gRunIdF = makeField("Run ID", gRunIdInput, "output/tela_continuum/");
    const gCacheModeF = makeField("Cache Mode", gCacheModeSelect);
    const gRetakeF = makeField("Retake Clip", gRetakeInput);
    const cacheGrid = el("div", "tela-director-grid is-2col");
    cacheGrid.append(gCacheModeF.wrap, gRetakeF.wrap);
    cacheCard.append(gRunIdF.wrap, cacheGrid);

    const decodeCard = el("div", "tela-director-card");
    decodeCard.append(el("div", "tela-director-section-label", "Decode & Seam Guard"));
    const gDecodeSelect = el("select");
    const gVideoSeamSelect = el("select");
    const gAudioSeamSelect = el("select");
    const gDecodeF = makeField("Decode Mode", gDecodeSelect);
    const gVideoSeamF = makeField("Video Seam", gVideoSeamSelect);
    const gAudioSeamF = makeField("Audio Seam", gAudioSeamSelect);
    const decodeGrid = el("div", "tela-director-grid");
    decodeGrid.append(gDecodeF.wrap, gVideoSeamF.wrap, gAudioSeamF.wrap);
    decodeCard.append(decodeGrid);

    const utilCard = el("div", "tela-director-card");
    utilCard.append(el("div", "tela-director-section-label", "Timeline Actions"));
    const utilNote = el("div", "tela-director-note", "Every render is archived as a separate take file. Force All creates fresh takes for every clip while keeping older takes intact.");
    const utilBtns = el("div", "tela-director-btn-group");
    const forceAllBtn = el("button", "tela-director-btn is-danger", "Force All (New Takes)");
    const assembleBtn = el("button", "tela-director-btn", "Assemble Cached");
    const refreshManifestBtn = el("button", "tela-director-btn", "↻ Reload Takes");
    forceAllBtn.type = assembleBtn.type = refreshManifestBtn.type = "button";
    utilBtns.append(forceAllBtn, assembleBtn, refreshManifestBtn);
    utilCard.append(utilNote, utilBtns);
    outputTab.inner.append(cacheCard, decodeCard, utilCard);

    // =========================================================================
    // PERSISTENT FOOTER ACTIONS
    // =========================================================================
    const footer = el("div", "tela-director-footer");
    const runPrimaryBtn = el("button", "tela-director-btn is-primary tela-director-footer-main", "▶ Render Missing");
    const retakeGroup = el("div", "tela-director-retake-group");
    const retakeBtn = el("button", "tela-director-btn is-warn", "↻ Retake #1");
    const autoSeedBtn = el("button", "tela-director-btn is-sm", "🎲");
    autoSeedBtn.setAttribute("aria-pressed", "true");
    autoSeedBtn.title = "Auto-roll a fresh seed on Retake (only affects the retaken clip)";
    autoSeedBtn.setAttribute("aria-label", "Auto-roll new seed on retake");
    retakeGroup.append(retakeBtn, autoSeedBtn);
    const cascadeBtn = el("button", "tela-director-btn is-warn", "⇉ Cascade #1→1");
    runPrimaryBtn.type = retakeBtn.type = autoSeedBtn.type = cascadeBtn.type = "button";
    footer.append(runPrimaryBtn, retakeGroup, cascadeBtn);

    root.append(srStatus, top, tablist, panelsWrap, footer);

    // =========================================================================
    // STATE & MANIFEST SYNC
    // =========================================================================
    let chunks = parseChunks(seqW.value);
    let selected = Math.max(0, Math.min(chunks.length - 1, (Number(widgets.retake_chunk?.value || 1) - 1)));
    let syncingFromUI = false;
    let timelineManifest = { version: 1, run_id: widgets.run_id?.value || "", chunks: {} };
    let pxPerSec = 44;
    let playheadSec = 0;
    let isPlaying = false;
    let playScope = "timeline"; // "timeline" | "clip"
    let loopPlayback = false;
    let autoRollSeed = true;
    let activeVideoSrc = "";
    let activeVideoClipIdx = -1;
    let rafId = null;
    let dragSourceIdx = -1;
    let ctxMenuEl = null;

    let pendingFileHandler = null;
    let noticeTimer = null;
    let manifestTimer = null;

    const announce = (msg) => {
        srStatus.textContent = msg;
    };

    const showNotice = (msg, isError = false) => {
        if (noticeTimer) clearTimeout(noticeTimer);
        uploadNotice.textContent = msg;
        uploadNotice.classList.toggle("is-error", isError);
        uploadNotice.hidden = false;
        announce(msg);
        noticeTimer = setTimeout(() => {
            uploadNotice.hidden = true;
        }, isError ? 5000 : 2800);
    };

    const closeCtxMenu = () => {
        if (ctxMenuEl) {
            ctxMenuEl.remove();
            ctxMenuEl = null;
        }
    };
    document.addEventListener("pointerdown", (e) => {
        if (ctxMenuEl && !ctxMenuEl.contains(e.target)) closeCtxMenu();
    });

    const getChunkId = (chunk, idx) => chunk?.directives?.id || `chunk_${String(idx + 1).padStart(3, "0")}`;

    const getChunkEntry = (chunk, idx) => {
        const cid = getChunkId(chunk, idx);
        return timelineManifest?.chunks?.[cid] || null;
    };

    const getActiveTake = (chunk, idx) => {
        const entry = getChunkEntry(chunk, idx);
        if (!entry || !Array.isArray(entry.takes) || !entry.takes.length) return null;
        const wanted = chunk?.directives?.take || entry.active_take;
        return entry.takes.find((t) => t.take_id === wanted) || entry.takes[entry.takes.length - 1] || null;
    };

    const estimateFrames = (chunk, idx) => {
        const d = chunk.directives || {};
        const take = getActiveTake(chunk, idx);
        const isClipCut = !!(d.clip && d.clip_role !== "continue");
        const isClipCont = !!(d.clip && d.clip_role === "continue");
        const isCut = isClipCut || (!isClipCont && (idx === 0 || !!d.cut));
        let frames = d.frames ? Number(d.frames)
            : d.seconds ? snapH3Frames(d.seconds)
            : snapH3Frames(widgets.chunk_seconds?.value ?? 5.0);
        let ov = (isCut || isClipCont) ? 0 : (d.history ? Number(d.history) : Number(widgets.history_frames?.value ?? 39));
        if (take && Number(take.frames) > 0) {
            frames = Number(take.frames);
            ov = isCut ? 0 : Number(take.history_frames || 0);
        }
        const netFrames = Math.max(1, frames - ov);
        return { frames, ov, netFrames, netSec: netFrames / H3_FPS, isCut, isClipCut, isClipCont };
    };

    const computeLayout = () => {
        let cursor = 0;
        const items = chunks.map((chunk, idx) => {
            const est = estimateFrames(chunk, idx);
            const startSec = cursor;
            const endSec = cursor + est.netSec;
            cursor = endSec;
            return { idx, chunk, ...est, startSec, endSec, widthPx: Math.max(72, Math.round(est.netSec * pxPerSec)) };
        });
        const totalSec = Math.max(0.1, cursor);
        let pxCursor = 4;
        for (const it of items) {
            it.leftPx = pxCursor;
            it.rightPx = pxCursor + it.widthPx;
            pxCursor += it.widthPx + 2;
        }
        return { items, totalSec, totalPx: Math.max(320, pxCursor + 24) };
    };

    const secToX = (sec, layout) => {
        for (const it of layout.items) {
            if (sec <= it.endSec || it === layout.items[layout.items.length - 1]) {
                const frac = it.netSec > 0 ? Math.max(0, Math.min(1, (sec - it.startSec) / it.netSec)) : 0;
                return it.leftPx + frac * it.widthPx;
            }
        }
        return 4;
    };

    const xToSec = (x, layout) => {
        for (const it of layout.items) {
            if (x <= it.rightPx || it === layout.items[layout.items.length - 1]) {
                const frac = it.widthPx > 0 ? Math.max(0, Math.min(1, (x - it.leftPx) / it.widthPx)) : 0;
                return it.startSec + frac * it.netSec;
            }
        }
        return 0;
    };

    const findClipAtSec = (sec, layout) => {
        for (const it of layout.items) {
            if (sec < it.endSec - 1e-4) return it;
        }
        return layout.items[layout.items.length - 1] || null;
    };

    const updatePlayheadVisual = (layout = null) => {
        const lay = layout || computeLayout();
        const x = secToX(playheadSec, lay);
        tlPlayhead.style.left = `${x}px`;
        monitorTcCur.textContent = formatTimecode(playheadSec);
        monitorTcTot.textContent = ` / ${formatTimecode(lay.totalSec)}`;
    };

    const loadMonitorForPlayhead = ({ autoplay = false } = {}) => {
        const lay = computeLayout();
        const target = playScope === "clip" ? lay.items[selected] : findClipAtSec(playheadSec, lay);
        if (!target) return;
        const { idx, chunk, startSec } = target;
        const d = chunk.directives || {};
        const take = getActiveTake(chunk, idx);
        const entry = getChunkEntry(chunk, idx);
        const takeCount = entry?.takes?.length || 0;

        monitorClipPill.textContent = `Clip #${idx + 1}`;
        if (take) {
            const tNum = take.take_number || (entry?.takes?.indexOf(take) + 1) || 1;
            monitorTakePill.textContent = `Take ${tNum}/${takeCount} · Cached`;
        } else if (d.clip) {
            monitorTakePill.textContent = d.clip_role === "continue" ? "Continue Clip" : "Hard Cut Clip";
        } else if (d.first_frame || d.last_frame) {
            monitorTakePill.textContent = "FL2VA Keyframe";
        } else {
            monitorTakePill.textContent = "Pending Render";
        }

        const videoUrl = take?.preview_url || (d.clip ? mediaViewUrl(d.clip) : "");
        const localOffset = Math.max(0, playheadSec - startSec);

        if (videoUrl) {
            monitorImg.hidden = true;
            monitorSlate.hidden = true;
            monitorVideo.hidden = false;
            if (activeVideoSrc !== videoUrl || activeVideoClipIdx !== idx) {
                activeVideoSrc = videoUrl;
                activeVideoClipIdx = idx;
                monitorVideo.src = videoUrl;
                monitorVideo.load();
                const seekOnReady = () => {
                    try {
                        monitorVideo.currentTime = Math.min(localOffset, Math.max(0, (monitorVideo.duration || localOffset) - 0.02));
                    } catch (_) { /* ignore */ }
                    if (autoplay && isPlaying) monitorVideo.play().catch(() => {});
                };
                monitorVideo.addEventListener("loadedmetadata", seekOnReady, { once: true });
            } else {
                if (Math.abs((monitorVideo.currentTime || 0) - localOffset) > 0.06) {
                    try {
                        monitorVideo.currentTime = localOffset;
                    } catch (_) { /* ignore */ }
                }
                if (autoplay && isPlaying) monitorVideo.play().catch(() => {});
            }
            return;
        }

        // No playable video yet: show FL2VA image or dark slate
        monitorVideo.pause();
        monitorVideo.hidden = true;
        activeVideoSrc = "";
        activeVideoClipIdx = -1;
        if (d.first_frame || d.last_frame) {
            monitorSlate.hidden = true;
            monitorImg.hidden = false;
            monitorImg.src = mediaViewUrl(d.first_frame || d.last_frame);
        } else {
            monitorImg.hidden = true;
            monitorSlate.hidden = false;
            monitorSlateTitle.textContent = `Clip #${idx + 1} — Pending Render`;
            monitorSlatePrompt.textContent = (chunk.prompt || "(no prompt yet)").slice(0, 140);
        }
    };

    const stopPlayback = () => {
        isPlaying = false;
        tPlayBtn.textContent = "▶";
        monitorVideo.pause();
        if (rafId != null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
    };

    const tickPlayback = () => {
        if (!isPlaying) return;
        const lay = computeLayout();
        const curItem = lay.items[activeVideoClipIdx];
        if (curItem && !monitorVideo.hidden && !monitorVideo.paused) {
            playheadSec = Math.min(lay.totalSec, curItem.startSec + (monitorVideo.currentTime || 0));
            updatePlayheadVisual(lay);
        }
        rafId = requestAnimationFrame(tickPlayback);
    };

    const startPlayback = () => {
        const lay = computeLayout();
        if (playScope === "clip") {
            const it = lay.items[selected];
            if (it && (playheadSec < it.startSec || playheadSec >= it.endSec - 0.05)) {
                playheadSec = it.startSec;
            }
        } else if (playheadSec >= lay.totalSec - 0.05) {
            playheadSec = 0;
        }
        isPlaying = true;
        tPlayBtn.textContent = "⏸";
        loadMonitorForPlayhead({ autoplay: true });
        if (rafId != null) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(tickPlayback);
    };

    monitorVideo.addEventListener("ended", () => {
        if (!isPlaying) return;
        const lay = computeLayout();
        if (playScope === "clip") {
            const it = lay.items[selected];
            if (loopPlayback && it) {
                playheadSec = it.startSec;
                loadMonitorForPlayhead({ autoplay: true });
            } else {
                stopPlayback();
            }
            return;
        }
        // Advance to next clip in Timeline mode
        const nextIdx = activeVideoClipIdx + 1;
        if (nextIdx < lay.items.length) {
            const nextIt = lay.items[nextIdx];
            selected = nextIdx;
            playheadSec = nextIt.startSec;
            renderAll();
            const hasVid = !!(getActiveTake(nextIt.chunk, nextIdx)?.preview_url || nextIt.chunk.directives?.clip);
            if (hasVid) {
                loadMonitorForPlayhead({ autoplay: true });
            } else {
                stopPlayback();
            }
        } else if (loopPlayback) {
            selected = 0;
            playheadSec = 0;
            renderAll();
            loadMonitorForPlayhead({ autoplay: true });
        } else {
            stopPlayback();
        }
    });

    const refreshManifest = async () => {
        const runId = String(widgets.run_id?.value || "").trim();
        if (!runId) return;
        const data = await fetchTimelineManifest(runId);
        if (data && typeof data === "object") {
            timelineManifest = data;
            renderAll();
        }
    };

    const scheduleManifestRefresh = () => {
        if (manifestTimer) clearTimeout(manifestTimer);
        manifestTimer = setTimeout(refreshManifest, 250);
    };

    // File Upload / Drop helpers
    const pickFiles = (accept, multiple, handler) => {
        pendingFileHandler = handler;
        hiddenFileInput.accept = accept;
        hiddenFileInput.multiple = !!multiple;
        hiddenFileInput.value = "";
        hiddenFileInput.click();
    };

    hiddenFileInput.addEventListener("change", async () => {
        const files = Array.from(hiddenFileInput.files || []);
        const handler = pendingFileHandler;
        pendingFileHandler = null;
        if (files.length && handler) await handler(files);
    });

    const attachUploadedMediaToChunk = (targetIdx, uploaded, preferredSlot = null) => {
        const chunk = chunks[targetIdx];
        if (!chunk) return;
        const d = chunk.directives;
        if (uploaded.kind === "video") {
            delete d.first_frame;
            delete d.last_frame;
            d.clip = uploaded.name;
            if (preferredSlot === "continue") {
                d.clip_role = "continue";
                delete d.cut;
            } else if (preferredSlot === "cut") {
                d.clip_role = "cut";
                if (targetIdx > 0) d.cut = true;
            } else {
                d.clip_role = (targetIdx > 0 && !d.cut) ? "continue" : "cut";
            }
        } else {
            delete d.clip;
            delete d.clip_role;
            if (preferredSlot === "last") d.last_frame = uploaded.name;
            else if (preferredSlot === "first") d.first_frame = uploaded.name;
            else if (!d.first_frame) d.first_frame = uploaded.name;
            else d.last_frame = uploaded.name;
        }
    };

    const handleDroppedFiles = async (files, { targetIdx = null, preferredSlot = null } = {}) => {
        const valid = Array.from(files || []).filter((f) => classifyMediaFile(f) !== null);
        if (!valid.length) {
            showNotice("Drop PNG/JPG/WebP images (FL2VA) or MP4/WebM/MOV video clips.", true);
            return;
        }
        showNotice(`Uploading ${valid.length} file${valid.length > 1 ? "s" : ""}...`);
        try {
            const uploaded = [];
            for (const f of valid) uploaded.push(await uploadContinuumMedia(f));
            if (targetIdx !== null && targetIdx >= 0 && targetIdx < chunks.length) {
                for (const item of uploaded) attachUploadedMediaToChunk(targetIdx, item, preferredSlot);
                selected = targetIdx;
            } else if (uploaded.length === 2 && uploaded[0].kind === "image" && uploaded[1].kind === "image") {
                chunks.push({
                    directives: {
                        id: newChunkId(),
                        ...(chunks.length > 0 ? { cut: true } : {}),
                        first_frame: uploaded[0].name,
                        last_frame: uploaded[1].name,
                    },
                    prompt: "",
                });
                selected = chunks.length - 1;
            } else {
                for (const item of uploaded) {
                    chunks.push({
                        directives: {
                            id: newChunkId(),
                            ...(chunks.length > 0 ? { cut: true } : {}),
                            ...(item.kind === "video"
                                ? { clip: item.name, clip_role: "cut" }
                                : { first_frame: item.name }),
                        },
                        prompt: "",
                    });
                    selected = chunks.length - 1;
                }
            }
            writeBack();
            renderAll();
            showNotice(`Added ${uploaded.length} media item${uploaded.length > 1 ? "s" : ""} to timeline.`);
        } catch (err) {
            showNotice(err?.message || "Media upload failed.", true);
        }
    };

    const bindDropTarget = (targetEl, onDropFiles) => {
        targetEl.addEventListener("dragover", (event) => {
            if (!event.dataTransfer?.types?.includes("Files")) return;
            event.preventDefault();
            event.stopPropagation();
            event.dataTransfer.dropEffect = "copy";
            targetEl.classList.add("is-dragover");
        });
        targetEl.addEventListener("dragleave", (event) => {
            if (!targetEl.contains(event.relatedTarget)) targetEl.classList.remove("is-dragover");
        });
        targetEl.addEventListener("drop", async (event) => {
            if (!event.dataTransfer?.files?.length) return;
            event.preventDefault();
            event.stopPropagation();
            targetEl.classList.remove("is-dragover");
            await onDropFiles(event.dataTransfer.files);
        });
    };

    bindDropTarget(tlV1, (files) => handleDroppedFiles(files, { targetIdx: null }));
    addMediaBtn.addEventListener("click", () => {
        pickFiles("image/*,video/*", true, (files) => handleDroppedFiles(files, { targetIdx: null }));
    });

    const writeBack = () => {
        syncingFromUI = true;
        const serialized = serializeChunks(chunks);
        seqW.value = serialized;
        rawArea.value = serialized;
        if (widgets.retake_chunk) {
            widgets.retake_chunk.value = selected + 1;
            if (document.activeElement !== gRetakeInput) gRetakeInput.value = String(selected + 1);
        }
        node.setDirtyCanvas?.(true, true);
        syncingFromUI = false;
    };

    const setCacheMode = (mode) => {
        if (!widgets.cache_mode) return;
        syncingFromUI = true;
        widgets.cache_mode.value = mode;
        widgets.cache_mode.callback?.(mode);
        if (document.activeElement !== gCacheModeSelect) gCacheModeSelect.value = mode;
        syncingFromUI = false;
    };

    const queueWithMode = async (mode, { rollSeedForSelected = false } = {}) => {
        stopPlayback();
        if (rollSeedForSelected && chunks[selected]) {
            const nextSeed = Math.floor(Math.random() * 1125899906842624);
            chunks[selected].directives.seed = String(nextSeed);
            delete chunks[selected].directives.take;
            seedInput.value = String(nextSeed);
        } else if (mode === "retake_single" && chunks[selected]) {
            delete chunks[selected].directives.take;
        }
        const prevMode = widgets.cache_mode?.value || "keep_existing";
        setCacheMode(mode);
        if (widgets.retake_chunk) {
            widgets.retake_chunk.value = selected + 1;
            widgets.retake_chunk.callback?.(selected + 1);
            if (document.activeElement !== gRetakeInput) gRetakeInput.value = String(selected + 1);
        }
        if (!isInputLinked(node, "sequence_prompt")) {
            writeBack();
        }
        try {
            if (typeof app.queuePrompt === "function") {
                await app.queuePrompt(0, 1);
            }
        } finally {
            // Never leave destructive one-shot modes stuck for subsequent Queue Prompt clicks!
            if (mode !== "keep_existing" && mode !== "reuse" && prevMode !== mode) {
                setCacheMode("keep_existing");
            }
        }
    };

    const selectTakeForChunk = async (idx, takeId) => {
        const chunk = chunks[idx];
        if (!chunk) return;
        const cid = getChunkId(chunk, idx);
        const runId = String(widgets.run_id?.value || "").trim();
        chunk.directives.take = takeId;
        writeBack();
        try {
            const updated = await postTimelineAction({
                action: "select_take",
                run_id: runId,
                chunk_id: cid,
                take_id: takeId,
            });
            timelineManifest = updated;
            showNotice(`Clip #${idx + 1} switched to ${takeId} (no regeneration needed).`);
        } catch (err) {
            showNotice(err?.message || "Failed to switch take.", true);
        }
        renderAll();
    };

    const deleteTakeForChunk = async (idx, takeId) => {
        const chunk = chunks[idx];
        if (!chunk) return;
        const cid = getChunkId(chunk, idx);
        const runId = String(widgets.run_id?.value || "").trim();
        try {
            const updated = await postTimelineAction({
                action: "delete_take",
                run_id: runId,
                chunk_id: cid,
                take_id: takeId,
            });
            if (chunk.directives.take === takeId) delete chunk.directives.take;
            timelineManifest = updated;
            writeBack();
            renderAll();
            showNotice(`Deleted ${takeId}.`);
        } catch (err) {
            showNotice(err?.message || "Failed to delete take.", true);
        }
    };

    const openClipContextMenu = (event, idx) => {
        event.preventDefault();
        event.stopPropagation();
        closeCtxMenu();
        selected = idx;
        renderAll();
        const chunk = chunks[idx];
        const d = chunk.directives || {};
        const menu = el("div", "tela-ctx-menu");
        menu.setAttribute("role", "menu");

        const addItem = (label, onClick, isDanger = false) => {
            const btn = el("button", "tela-ctx-item" + (isDanger ? " is-danger" : ""), label);
            btn.type = "button";
            btn.setAttribute("role", "menuitem");
            btn.addEventListener("click", () => {
                closeCtxMenu();
                onClick();
            });
            menu.append(btn);
        };

        addItem(`↻ Retake Clip #${idx + 1} (New Seed)`, () => queueWithMode("retake_single", { rollSeedForSelected: true }));
        addItem(`↻ Retake Clip #${idx + 1} (Same Seed)`, () => queueWithMode("retake_single", { rollSeedForSelected: false }));
        addItem(`⇉ Cascade Retake #${idx + 1}→${chunks.length}`, () => queueWithMode("retake_cascade"));
        menu.append(el("div", "tela-ctx-sep"));
        if (idx > 0) {
            addItem(d.cut ? "↪ Switch to Continue" : "✂ Switch to Hard Cut", () => {
                if (d.cut) delete d.cut;
                else d.cut = true;
                writeBack();
                renderAll();
            });
        }
        addItem(d.lock ? "🔓 Unlock Clip" : "🔒 Lock Clip", () => {
            if (d.lock) delete d.lock;
            else d.lock = true;
            writeBack();
            renderAll();
        });
        addItem("Duplicate Clip", () => dupBtn.click());
        if (chunks.length > 1) {
            menu.append(el("div", "tela-ctx-sep"));
            addItem("Delete Clip", () => delBtn.click(), true);
        }

        document.body.append(menu);
        const rect = menu.getBoundingClientRect();
        const left = Math.max(4, Math.min(event.clientX, window.innerWidth - rect.width - 8));
        const topPos = Math.max(4, Math.min(event.clientY, window.innerHeight - rect.height - 8));
        menu.style.left = `${left}px`;
        menu.style.top = `${topPos}px`;
        ctxMenuEl = menu;
    };

    // =========================================================================
    // RENDERING
    // =========================================================================
    const updateDerivedUI = (layout = null) => {
        const lay = layout || computeLayout();
        const hasDriving = isInputLinked(node, "driving_audio");
        audioChip.hidden = !hasDriving;
        modeChip.textContent = String(widgets.mode?.value || "Ref2VA");

        const defFrames = snapH3Frames(widgets.chunk_seconds?.value ?? 5.0);
        if (!isInputLinked(node, "chunk_seconds")) gChunkSecF.hint.textContent = `${defFrames}f`;
        const defHist = Number(widgets.history_frames?.value ?? 39);
        if (!isInputLinked(node, "history_frames")) gHistF.hint.textContent = `${(defHist / H3_FPS).toFixed(2)}s`;

        const driftVal = String(widgets.drift_control?.value || "anchor");
        const usesAnchor = driftVal === "anchor" || driftVal === "dynamic_anchor";
        gAnchorStrF.wrap.classList.toggle("is-disabled", !usesAnchor);
        gAnchorStrInput.disabled = !usesAnchor || isInputLinked(node, "anchor_strength");

        const decodeVal = String(widgets.decode_mode?.value || "stitched_video");
        const isLatentOnly = decodeVal === "latent_only";
        gVideoSeamF.wrap.classList.toggle("is-disabled", isLatentOnly);
        gVideoSeamSelect.disabled = isLatentOnly || isInputLinked(node, "video_seam");

        gAudioSeamF.wrap.classList.toggle("is-disabled", hasDriving);
        if (!isInputLinked(node, "audio_seam")) gAudioSeamF.hint.textContent = hasDriving ? "locked" : "";

        sharedBadge.hidden = !(widgets.shared_prompt?.value || "").trim();

        const w = widgets.width?.value ?? 544;
        const h = widgets.height?.value ?? 960;
        const runLabel = widgets.run_id?.value ? ` · ${widgets.run_id.value}` : "";
        meta.textContent = `${chunks.length}ch · ${formatTimecode(lay.totalSec)} · ${w}×${h}${runLabel}`;
        if (storyboardTab.badge) storyboardTab.badge.textContent = String(chunks.length);

        // Dynamic non-regenerating primary action label
        let missingCount = 0;
        chunks.forEach((c, i) => {
            if (!getActiveTake(c, i)) missingCount += 1;
        });
        if (missingCount === 0) {
            runPrimaryBtn.textContent = "▶ Assemble Timeline (All Cached)";
            runPrimaryBtn.dataset.mode = "assemble_only";
        } else if (missingCount < chunks.length) {
            runPrimaryBtn.textContent = `▶ Render Missing (${missingCount} clip${missingCount > 1 ? "s" : ""})`;
            runPrimaryBtn.dataset.mode = "keep_existing";
        } else {
            runPrimaryBtn.textContent = `▶ Render Timeline (${chunks.length} clip${chunks.length > 1 ? "s" : ""})`;
            runPrimaryBtn.dataset.mode = "keep_existing";
        }
    };

    const renderTimeline = (layout) => {
        tlCanvas.style.width = `${layout.totalPx}px`;

        // 1) Ruler ticks
        tlRuler.replaceChildren();
        const stepSec = pxPerSec >= 90 ? 1 : (pxPerSec >= 45 ? 2 : 5);
        const maxSec = Math.ceil(layout.totalSec) + stepSec;
        for (let s = 0; s <= maxSec; s += 1) {
            const x = secToX(Math.min(s, layout.totalSec), layout) + (s > layout.totalSec ? (s - layout.totalSec) * pxPerSec : 0);
            const isMajor = s % stepSec === 0;
            const tick = el("div", "tela-tl-tick" + (isMajor ? " is-major" : ""));
            tick.style.left = `${x}px`;
            if (isMajor) {
                tick.append(el("span", "tela-tl-tick-label", formatRulerTime(s)));
            }
            tlRuler.append(tick);
        }

        // 2) V1 Video Track
        tlV1.replaceChildren();
        layout.items.forEach((item) => {
            const { idx, chunk, frames, ov, netSec, isCut, isClipCut, isClipCont, widthPx } = item;
            const d = chunk.directives || {};
            const hasFL2VA = !!(d.first_frame || d.last_frame);
            const take = getActiveTake(chunk, idx);
            const entry = getChunkEntry(chunk, idx);
            const takeCount = entry?.takes?.length || 0;

            const cls = ["tela-tl-clip"];
            if (idx === selected) cls.push("is-selected");
            if (idx > 0 && isCut) cls.push("is-cut-left");
            if (isClipCut || isClipCont) cls.push("is-clip-media");
            else if (hasFL2VA) cls.push("is-fl2va");
            else if (!isCut) cls.push("is-cont");

            const block = el("div", cls.join(" "));
            block.style.width = `${widthPx}px`;
            block.draggable = true;
            block.tabIndex = 0;
            block.setAttribute("role", "button");
            block.setAttribute("aria-pressed", String(idx === selected));

            if (take?.filmstrip_url) {
                block.style.backgroundImage = `url("${take.filmstrip_url}")`;
            } else if (d.first_frame || d.last_frame) {
                block.style.backgroundImage = `url("${mediaViewUrl(d.first_frame || d.last_frame)}")`;
                block.style.backgroundSize = "cover";
            }

            if (ov > 0 && !isCut) {
                const ovFrac = Math.min(0.45, (ov / H3_FPS) / Math.max(0.1, netSec));
                const band = el("div", "tela-tl-overlap-band");
                band.style.width = `${Math.max(8, Math.round(widthPx * ovFrac))}px`;
                band.title = `${ov}f continuation overlap`;
                block.append(band);
            }

            const head = el("div", "tela-tl-clip-head");
            const dot = el("span", "tela-tl-status-dot " + (take ? "is-cached" : "is-pending"));
            dot.title = take ? "Cached take on disk" : "Pending render";
            head.append(dot, el("span", "", `#${idx + 1}`));

            let badgeClass = idx === 0 ? "is-start" : (isCut ? "is-cut" : "is-cont");
            let badgeLabel = idx === 0 ? "START" : (isCut ? "CUT" : "CONT");
            if (isClipCut) { badgeClass = "is-clip-cut"; badgeLabel = "CLIP"; }
            else if (isClipCont) { badgeClass = "is-clip-cont"; badgeLabel = "CONT"; }
            else if (hasFL2VA) { badgeClass = "is-fl2va"; badgeLabel = "FL2VA"; }
            head.append(el("span", `tela-chunk-badge ${badgeClass}`, badgeLabel));
            if (d.lock) head.append(el("span", "", "🔒"));
            head.append(el("span", "tela-tl-dur", `${netSec.toFixed(1)}s`));

            const foot = el("div", "tela-tl-clip-foot");
            const snippet = d.clip
                ? (chunk.prompt || mediaShortName(d.clip)).replace(/\s+/g, " ").trim()
                : ((chunk.prompt || "").replace(/\s+/g, " ").trim() || "(empty prompt)");
            foot.append(el("span", "tela-tl-clip-snippet", snippet));
            if (takeCount > 0) {
                const tNum = take?.take_number || takeCount;
                foot.append(el("span", "tela-tl-take-pill", `T${tNum}/${takeCount}`));
            }
            block.append(head, foot);
            block.title = `Clip #${idx + 1} · ${formatTimecode(item.startSec)} → ${formatTimecode(item.endSec)} (${frames}f${ov ? `, ${ov}f ov` : ""})\n${snippet}`;

            block.addEventListener("click", (e) => {
                e.stopPropagation();
                selected = idx;
                playheadSec = item.startSec;
                if (widgets.retake_chunk) widgets.retake_chunk.value = selected + 1;
                if (document.activeElement !== gRetakeInput) gRetakeInput.value = String(selected + 1);
                renderAll();
                loadMonitorForPlayhead({ autoplay: isPlaying });
            });
            block.addEventListener("contextmenu", (e) => openClipContextMenu(e, idx));

            // Drag-to-reorder clips (preserves chunk id & takes!)
            block.addEventListener("dragstart", (e) => {
                dragSourceIdx = idx;
                block.classList.add("is-dragging");
                e.dataTransfer.effectAllowed = "move";
                e.dataTransfer.setData("text/x-tela-clip-idx", String(idx));
            });
            block.addEventListener("dragend", () => {
                dragSourceIdx = -1;
                block.classList.remove("is-dragging");
                tlV1.querySelectorAll(".is-drop-before, .is-drop-after").forEach((elItem) => {
                    elItem.classList.remove("is-drop-before", "is-drop-after");
                });
            });
            block.addEventListener("dragover", (e) => {
                if (dragSourceIdx >= 0 && dragSourceIdx !== idx) {
                    e.preventDefault();
                    e.stopPropagation();
                    const rect = block.getBoundingClientRect();
                    const before = e.clientX < rect.left + rect.width / 2;
                    block.classList.toggle("is-drop-before", before);
                    block.classList.toggle("is-drop-after", !before);
                }
            });
            block.addEventListener("dragleave", () => {
                block.classList.remove("is-drop-before", "is-drop-after");
            });
            block.addEventListener("drop", (e) => {
                if (dragSourceIdx >= 0 && dragSourceIdx !== idx) {
                    e.preventDefault();
                    e.stopPropagation();
                    const rect = block.getBoundingClientRect();
                    const before = e.clientX < rect.left + rect.width / 2;
                    const [moved] = chunks.splice(dragSourceIdx, 1);
                    let target = before ? idx : idx + 1;
                    if (dragSourceIdx < target) target -= 1;
                    chunks.splice(target, 0, moved);
                    selected = target;
                    delete chunks[0].directives.cut;
                    delete chunks[0].directives.anchor_reset;
                    dragSourceIdx = -1;
                    writeBack();
                    renderAll();
                    showNotice(`Moved clip to position #${target + 1} (saved takes preserved).`);
                }
            });
            bindDropTarget(block, (files) => handleDroppedFiles(files, { targetIdx: idx }));
            tlV1.append(block);
        });

        // 3) A1 Audio Track
        tlA1.replaceChildren();
        const hasDriving = isInputLinked(node, "driving_audio");
        if (hasDriving) {
            const bar = el("div", "tela-tl-audio-clip is-driving", "♪ Driving Audio Track (Master Locked)");
            tlA1.append(bar);
        } else {
            layout.items.forEach((item) => {
                const { idx, chunk, widthPx } = item;
                const d = chunk.directives || {};
                const isSilent = !!d.silent || d.dialogue === "none" || d.speaker === "none";
                const label = isSilent
                    ? "🔇 Silent"
                    : (d.speaker ? `🎤 ${d.speaker}` : (d.mute_audio ? `♪ -${d.mute_audio}` : "♪ Audio"));
                const aBlock = el(
                    "button",
                    "tela-tl-audio-clip" + (isSilent ? " is-silent" : "") + (idx === selected ? " is-selected" : ""),
                    label,
                );
                aBlock.type = "button";
                aBlock.style.width = `${widthPx}px`;
                aBlock.title = "Click to select clip & toggle silent audio gating";
                aBlock.addEventListener("click", () => {
                    selected = idx;
                    if (d.silent) delete d.silent;
                    else d.silent = true;
                    writeBack();
                    renderAll();
                });
                tlA1.append(aBlock);
            });
        }

        updatePlayheadVisual(layout);
    };

    const renderTakesBin = () => {
        takesStrip.replaceChildren();
        const chunk = chunks[selected];
        if (!chunk) return;
        const entry = getChunkEntry(chunk, selected);
        const takes = entry?.takes || [];
        const activeTake = getActiveTake(chunk, selected);
        takesTitle.textContent = `Saved Takes (${takes.length})`;

        if (!takes.length) {
            takesStrip.append(el("div", "tela-director-note", "No saved takes yet for this clip. Click Render Missing to generate Take 1."));
            return;
        }

        takes.forEach((t, pos) => {
            const isActive = activeTake?.take_id === t.take_id;
            const card = el("button", "tela-take-card" + (isActive ? " is-active" : ""));
            card.type = "button";
            card.title = `Take ${t.take_number || pos + 1} · seed ${t.seed ?? "?"} · ${t.frames || "?"}f\n${t.body || t.prompt || ""}`;

            const thumb = el("div", "tela-take-thumb");
            if (t.filmstrip_url) {
                thumb.style.backgroundImage = `url("${t.filmstrip_url}")`;
            } else {
                thumb.textContent = `${t.frames || "?"}f`;
            }

            const row = el("div", "tela-take-row");
            row.append(el("span", "", `Take ${t.take_number || pos + 1}`));
            if (isActive) row.append(el("span", "tela-take-active-tag", "ACTIVE"));

            const durStr = t.net_frames ? `${(t.net_frames / H3_FPS).toFixed(1)}s` : "";
            const timeStr = formatClockTime(t.created_at);
            const metaLine = el("div", "tela-take-meta", `s:${t.seed ?? "?"} · ${durStr}${timeStr ? ` · ${timeStr}` : ""}`);

            card.append(thumb, row, metaLine);
            if (!isActive) {
                const delTakeBtn = el("button", "tela-take-del", "×");
                delTakeBtn.type = "button";
                delTakeBtn.title = `Delete Take ${t.take_number || pos + 1}`;
                delTakeBtn.setAttribute("aria-label", `Delete Take ${t.take_number || pos + 1}`);
                delTakeBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    deleteTakeForChunk(selected, t.take_id);
                });
                card.append(delTakeBtn);
            }

            card.addEventListener("click", () => {
                if (!isActive) selectTakeForChunk(selected, t.take_id);
                else {
                    playScope = "clip";
                    tScopeBtn.textContent = "Clip";
                    tScopeBtn.setAttribute("aria-pressed", "false");
                    loadMonitorForPlayhead({ autoplay: false });
                }
            });
            takesStrip.append(card);
        });
    };

    const renderMediaStage = () => {
        mediaStage.replaceChildren();
        const chunk = chunks[selected];
        if (!chunk) return;
        const d = chunk.directives || {};
        const isFL2VAMode = String(widgets.mode?.value || "") === "FL2VA";

        if (d.clip) {
            const isCont = d.clip_role === "continue";
            const clipBox = el("div", "tela-clip-preview");
            const vid = el("video", "tela-clip-video");
            vid.src = mediaViewUrl(d.clip);
            vid.controls = true; vid.muted = true; vid.playsInline = true; vid.preload = "metadata";

            const clipMeta = el("div", "tela-clip-controls");
            const nameEl = el("div", "tela-clip-name", mediaShortName(d.clip));
            nameEl.title = d.clip;

            const roleGroup = el("div", "tela-director-btn-group");
            const cutRoleBtn = el("button", "tela-director-btn is-sm" + (!isCont ? " is-active" : ""), "✂ Hard Cut Clip");
            const contRoleBtn = el("button", "tela-director-btn is-sm" + (isCont ? " is-active-cont" : ""), "↪ Use to Continue");
            const replaceBtn = el("button", "tela-director-btn is-sm", "Replace");
            const removeBtn = el("button", "tela-director-btn is-sm is-danger", "×");
            cutRoleBtn.type = contRoleBtn.type = replaceBtn.type = removeBtn.type = "button";
            removeBtn.setAttribute("aria-label", "Remove video clip");

            cutRoleBtn.addEventListener("click", () => {
                d.clip_role = "cut"; if (selected > 0) d.cut = true; writeBack(); renderAll();
            });
            contRoleBtn.addEventListener("click", () => {
                d.clip_role = "continue"; delete d.cut; writeBack(); renderAll();
            });
            replaceBtn.addEventListener("click", () => {
                pickFiles("video/*", false, (files) => handleDroppedFiles(files, { targetIdx: selected, preferredSlot: isCont ? "continue" : "cut" }));
            });
            removeBtn.addEventListener("click", () => {
                delete d.clip; delete d.clip_role; writeBack(); renderAll();
            });
            roleGroup.append(cutRoleBtn, contRoleBtn, replaceBtn, removeBtn);
            clipMeta.append(nameEl, roleGroup);
            clipBox.append(vid, clipMeta);
            bindDropTarget(clipBox, (files) => handleDroppedFiles(files, { targetIdx: selected }));
            mediaStage.append(clipBox);
            return;
        }

        if (d.first_frame || d.last_frame || isFL2VAMode) {
            const flRow = el("div", "tela-fl2va-row");
            const makeSlot = (slotKey, label) => {
                const relPath = d[slotKey];
                const slot = el("div", "tela-fl2va-slot" + (relPath ? " has-img" : ""));
                const head = el("div", "tela-fl2va-slot-head");
                head.append(el("span", "", label));
                if (relPath) {
                    const clr = el("button", "tela-fl2va-clear", "×");
                    clr.type = "button"; clr.setAttribute("aria-label", `Clear ${label}`);
                    clr.addEventListener("click", (e) => { e.stopPropagation(); delete d[slotKey]; writeBack(); renderAll(); });
                    head.append(clr);
                }
                slot.append(head);
                if (relPath) {
                    const img = el("img", "tela-fl2va-img"); img.src = mediaViewUrl(relPath); img.alt = label;
                    slot.append(img);
                } else {
                    slot.append(el("div", "tela-fl2va-empty", "Drop image or click"));
                }
                slot.addEventListener("click", () => pickFiles("image/*", false, (files) => handleDroppedFiles(files, { targetIdx: selected, preferredSlot: slotKey === "first_frame" ? "first" : "last" })));
                bindDropTarget(slot, (files) => handleDroppedFiles(files, { targetIdx: selected, preferredSlot: slotKey === "first_frame" ? "first" : "last" }));
                return slot;
            };
            const firstSlot = makeSlot("first_frame", "First Frame");
            const swapBtn = el("button", "tela-director-btn is-sm", "⇄");
            swapBtn.type = "button"; swapBtn.setAttribute("aria-label", "Swap first and last frame");
            swapBtn.disabled = !d.first_frame && !d.last_frame;
            swapBtn.addEventListener("click", () => {
                const tmp = d.first_frame;
                if (d.last_frame) d.first_frame = d.last_frame; else delete d.first_frame;
                if (tmp) d.last_frame = tmp; else delete d.last_frame;
                writeBack(); renderAll();
            });
            flRow.append(firstSlot, swapBtn, makeSlot("last_frame", "Last Frame"));
            mediaStage.append(flRow);
            return;
        }

        const dropBar = el("button", "tela-media-dropbar");
        dropBar.type = "button";
        dropBar.textContent = "Drop image (FL2VA) or video clip (Hard Cut / Continue) — or click to browse";
        dropBar.addEventListener("click", () => pickFiles("image/*,video/*", true, (files) => handleDroppedFiles(files, { targetIdx: selected })));
        bindDropTarget(dropBar, (files) => handleDroppedFiles(files, { targetIdx: selected }));
        mediaStage.append(dropBar);
    };

    const renderEditor = (layout) => {
        const chunk = chunks[selected];
        if (!chunk) return;
        const item = layout.items[selected];
        const d = chunk.directives || {};
        const isFirst = selected === 0;
        const isCut = isFirst || !!d.cut;

        editorTitle.textContent = `Clip #${selected + 1}`;
        editorDur.textContent = item
            ? `${formatTimecode(item.startSec)} → ${formatTimecode(item.endSec)} · ${item.frames}f${item.ov ? ` (${item.ov}f ov)` : ""}`
            : "";

        cutToggleBtn.textContent = isFirst ? "Opening Shot" : (d.cut ? "✂ Hard Cut" : "↪ Continue");
        cutToggleBtn.disabled = isFirst;
        cutToggleBtn.classList.toggle("is-active", !isFirst && !!d.cut);
        lockToggleBtn.textContent = d.lock ? "🔒 Locked" : "🔓 Lock";
        lockToggleBtn.setAttribute("aria-pressed", String(!!d.lock));

        moveLeftBtn.setAttribute("aria-disabled", String(isFirst));
        moveRightBtn.setAttribute("aria-disabled", String(selected >= chunks.length - 1));
        delBtn.setAttribute("aria-disabled", String(chunks.length <= 1));

        const defSec = Number(widgets.chunk_seconds?.value ?? 5.0);
        const baseSeed = Number(widgets.base_seed?.value ?? 42);
        const defCont = String(widgets.continuation_mode?.value ?? "audio_video");
        const defHist = Number(widgets.history_frames?.value ?? 39);
        const defSteps = Number(widgets.steps?.value ?? 8);
        const defDenoise = Number(widgets.denoise?.value ?? 1.0);

        secInput.placeholder = `${defSec}s`;
        seedInput.placeholder = `${baseSeed + selected}`;
        if (modeSelect.options[0]) modeSelect.options[0].textContent = `default (${defCont})`;
        histInput.placeholder = `${defHist}f`;
        stepsInput.placeholder = `${defSteps}`;
        denoiseInput.placeholder = `${defDenoise}`;

        secInput.value = d.seconds ?? "";
        seedInput.value = d.seed ?? "";
        modeSelect.value = d.mode ?? "";
        histInput.value = d.history ?? "";
        histInput.disabled = isCut;
        histField.wrap.classList.toggle("is-disabled", isCut);
        stepsInput.value = d.steps ?? "";
        denoiseInput.value = d.denoise ?? "";
        speakerInput.value = d.speaker ?? "";
        muteAudioInput.value = d.mute_audio ?? "";
        silentCheck.checked = !!d.silent;
        anchorResetCheck.checked = !!d.anchor_reset;
        anchorResetCheck.disabled = isFirst;

        const ovrCount = countOverrides(chunk, isFirst);
        ovrBadge.hidden = ovrCount === 0;
        ovrBadge.textContent = String(ovrCount);
        clearOvrBtn.disabled = ovrCount === 0;

        if (document.activeElement !== promptInput) {
            promptInput.value = chunk.prompt || "";
        }
        renderTakesBin();
        renderMediaStage();

        retakeBtn.textContent = `↻ Retake #${selected + 1}`;
        cascadeBtn.textContent = `⇉ Cascade #${selected + 1}→${chunks.length}`;
    };

    const renderAll = () => {
        selected = Math.max(0, Math.min(chunks.length - 1, selected));
        const layout = computeLayout();
        playheadSec = Math.max(0, Math.min(layout.totalSec, playheadSec));
        updateDerivedUI(layout);
        renderTimeline(layout);
        renderEditor(layout);
        if (!isPlaying) loadMonitorForPlayhead({ autoplay: false });
        if (document.activeElement !== rawArea) rawArea.value = seqW.value || "";
    };

    const syncAllFromNode = () => {
        for (const b of nativeBindings) b.readToUI();
        chunks = parseChunks(seqW.value);
        selected = Math.max(0, Math.min(chunks.length - 1, (Number(widgets.retake_chunk?.value || 1) - 1)));
        renderAll();
        scheduleManifestRefresh();
    };

    // =========================================================================
    // INTERACTIONS: RULER SCRUB, TRANSPORT, ZOOM, BUTTONS
    // =========================================================================
    let scrubbing = false;
    const scrubAtClientX = (clientX) => {
        const rect = tlCanvas.getBoundingClientRect();
        const x = clientX - rect.left;
        const lay = computeLayout();
        playheadSec = xToSec(x, lay);
        const hit = findClipAtSec(playheadSec, lay);
        if (hit && hit.idx !== selected) {
            selected = hit.idx;
            renderEditor(lay);
            tlV1.querySelectorAll(".tela-tl-clip").forEach((c, i) => c.classList.toggle("is-selected", i === selected));
        }
        updatePlayheadVisual(lay);
        loadMonitorForPlayhead({ autoplay: isPlaying });
    };

    tlRuler.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        scrubbing = true;
        tlRuler.setPointerCapture?.(e.pointerId);
        scrubAtClientX(e.clientX);
    });
    tlRuler.addEventListener("pointermove", (e) => {
        if (!scrubbing) return;
        e.preventDefault();
        scrubAtClientX(e.clientX);
    });
    tlRuler.addEventListener("pointerup", (e) => {
        if (!scrubbing) return;
        scrubbing = false;
        tlRuler.releasePointerCapture?.(e.pointerId);
    });

    tPlayBtn.addEventListener("click", () => (isPlaying ? stopPlayback() : startPlayback()));
    tStartBtn.addEventListener("click", () => {
        stopPlayback();
        const lay = computeLayout();
        playheadSec = playScope === "clip" ? (lay.items[selected]?.startSec || 0) : 0;
        if (playScope === "timeline") selected = 0;
        renderAll();
    });
    tPrevFrameBtn.addEventListener("click", () => {
        stopPlayback();
        playheadSec = Math.max(0, playheadSec - (1 / H3_FPS));
        updatePlayheadVisual();
        loadMonitorForPlayhead({ autoplay: false });
    });
    tNextFrameBtn.addEventListener("click", () => {
        stopPlayback();
        const lay = computeLayout();
        playheadSec = Math.min(lay.totalSec, playheadSec + (1 / H3_FPS));
        updatePlayheadVisual(lay);
        loadMonitorForPlayhead({ autoplay: false });
    });
    tNextClipBtn.addEventListener("click", () => {
        stopPlayback();
        const lay = computeLayout();
        selected = (selected + 1) % chunks.length;
        playheadSec = lay.items[selected]?.startSec || 0;
        renderAll();
    });
    tScopeBtn.addEventListener("click", () => {
        playScope = playScope === "timeline" ? "clip" : "timeline";
        tScopeBtn.textContent = playScope === "timeline" ? "Timeline" : "Clip";
        tScopeBtn.setAttribute("aria-pressed", String(playScope === "timeline"));
        loadMonitorForPlayhead({ autoplay: isPlaying });
    });
    tMuteBtn.addEventListener("click", () => {
        monitorVideo.muted = !monitorVideo.muted;
        tMuteBtn.textContent = monitorVideo.muted ? "🔇" : "🔊";
        tMuteBtn.setAttribute("aria-pressed", String(monitorVideo.muted));
    });
    tLoopBtn.addEventListener("click", () => {
        loopPlayback = !loopPlayback;
        tLoopBtn.setAttribute("aria-pressed", String(loopPlayback));
    });
    tCollapseBtn.addEventListener("click", () => {
        const collapsed = monitor.classList.toggle("is-collapsed");
        tCollapseBtn.textContent = collapsed ? "▸" : "▾";
        tCollapseBtn.setAttribute("aria-pressed", String(collapsed));
    });

    monitorStage.addEventListener("keydown", (e) => {
        if (e.key === " ") { e.preventDefault(); tPlayBtn.click(); }
        else if (e.key === "ArrowLeft") { e.preventDefault(); tPrevFrameBtn.click(); }
        else if (e.key === "ArrowRight") { e.preventDefault(); tNextFrameBtn.click(); }
    });

    // Zoom controls
    const setZoom = (val) => {
        pxPerSec = Math.max(20, Math.min(140, Math.round(Number(val) || 44)));
        zoomSlider.value = String(pxPerSec);
        renderTimeline(computeLayout());
    };
    zoomSlider.addEventListener("input", () => setZoom(zoomSlider.value));
    zoomOutBtn.addEventListener("click", () => setZoom(pxPerSec - 12));
    zoomInBtn.addEventListener("click", () => setZoom(pxPerSec + 12));
    zoomFitBtn.addEventListener("click", () => {
        const lay = computeLayout();
        const avail = Math.max(220, tlViewport.clientWidth - 28);
        setZoom(avail / Math.max(1, lay.totalSec));
    });
    tlViewport.addEventListener("wheel", (e) => {
        if (e.ctrlKey) {
            e.preventDefault();
            e.stopPropagation();
            setZoom(pxPerSec + (e.deltaY < 0 ? 10 : -10));
        }
    }, { passive: false });

    // Bind native widgets
    bindNative("mode", gModeSelect, { fieldWrap: gModeF.wrap, hintEl: gModeF.hint, onAfter: renderAll });
    bindNative("width", gWidthInput, { type: "int", fieldWrap: gWidthF.wrap, hintEl: gWidthF.hint, onAfter: () => updateDerivedUI() });
    bindNative("height", gHeightInput, { type: "int", fieldWrap: gHeightF.wrap, hintEl: gHeightF.hint, onAfter: () => updateDerivedUI() });
    bindNative("chunk_seconds", gChunkSecInput, { type: "float", fieldWrap: gChunkSecF.wrap, hintEl: gChunkSecF.hint, onAfter: renderAll });
    bindNative("history_frames", gHistInput, { type: "int", fieldWrap: gHistF.wrap, hintEl: gHistF.hint, onAfter: renderAll });
    bindNative("continuation_mode", gContModeSelect, { fieldWrap: gContModeF.wrap, hintEl: gContModeF.hint, onAfter: () => renderEditor(computeLayout()) });
    bindNative("chunk_count", gChunkCountInput, { type: "int", fieldWrap: gChunkCountF.wrap, hintEl: gChunkCountF.hint });
    bindNative("sampler", gSamplerSelect, { fieldWrap: gSamplerF.wrap, hintEl: gSamplerF.hint });
    bindNative("steps", gStepsInput, { type: "int", fieldWrap: gStepsF.wrap, hintEl: gStepsF.hint, onAfter: () => renderEditor(computeLayout()) });
    bindNative("denoise", gDenoiseInput, { type: "float", fieldWrap: gDenoiseF.wrap, hintEl: gDenoiseF.hint, onAfter: () => renderEditor(computeLayout()) });
    bindNative("base_seed", gSeedInput, { type: "int", fieldWrap: gSeedF.wrap, hintEl: gSeedF.hint, onAfter: () => renderEditor(computeLayout()) });
    bindNative("control_after_generate", gAfterGenSelect, { fieldWrap: gAfterGenF.wrap, hintEl: gAfterGenF.hint });
    bindNative("drift_control", gDriftSelect, { fieldWrap: gDriftF.wrap, hintEl: gDriftF.hint, onAfter: () => updateDerivedUI() });
    bindNative("anchor_strength", gAnchorStrInput, { type: "float", fieldWrap: gAnchorStrF.wrap, hintEl: gAnchorStrF.hint });
    bindNative("scheduler", gSchedSelect, { fieldWrap: gSchedF.wrap, hintEl: gSchedF.hint });
    bindNative("video_shift", gVShiftInput, { type: "float", fieldWrap: gVShiftF.wrap, hintEl: gVShiftF.hint });
    bindNative("audio_shift", gAShiftInput, { type: "float", fieldWrap: gAShiftF.wrap, hintEl: gAShiftF.hint });
    bindNative("run_id", gRunIdInput, { fieldWrap: gRunIdF.wrap, hintEl: gRunIdF.hint, onAfter: () => { updateDerivedUI(); scheduleManifestRefresh(); } });
    bindNative("cache_mode", gCacheModeSelect, { fieldWrap: gCacheModeF.wrap, hintEl: gCacheModeF.hint });
    bindNative("retake_chunk", gRetakeInput, {
        type: "int",
        fieldWrap: gRetakeF.wrap,
        hintEl: gRetakeF.hint,
        onAfter: (val) => {
            const idx = Math.max(0, Math.min(chunks.length - 1, Number(val || 1) - 1));
            if (idx !== selected) { selected = idx; renderAll(); }
        },
    });
    bindNative("decode_mode", gDecodeSelect, { fieldWrap: gDecodeF.wrap, hintEl: gDecodeF.hint, onAfter: () => updateDerivedUI() });
    bindNative("video_seam", gVideoSeamSelect, { fieldWrap: gVideoSeamF.wrap, hintEl: gVideoSeamF.hint });
    bindNative("audio_seam", gAudioSeamSelect, { fieldWrap: gAudioSeamF.wrap, hintEl: gAudioSeamF.hint });
    bindNative("shared_prompt", sharedArea, { onAfter: () => updateDerivedUI() });

    const afterGenW = widgets.control_after_generate;
    if (afterGenW && typeof afterGenW.afterQueued === "function") {
        const origAfterQueued = afterGenW.afterQueued;
        afterGenW.afterQueued = function (...args) {
            const r = origAfterQueued.apply(this, args);
            syncAllFromNode();
            return r;
        };
    }

    swapSizeBtn.addEventListener("click", () => {
        if (!widgets.width || !widgets.height) return;
        if (isInputLinked(node, "width") || isInputLinked(node, "height")) return;
        const w = widgets.width.value, h = widgets.height.value;
        syncingFromUI = true;
        widgets.width.value = h; widgets.height.value = w;
        widgets.width.callback?.(h); widgets.height.callback?.(w);
        gWidthInput.value = String(h); gHeightInput.value = String(w);
        node.setDirtyCanvas?.(true, true);
        syncingFromUI = false;
        updateDerivedUI();
    });

    // Clip editing actions
    addContBtn.addEventListener("click", () => {
        chunks.push({ directives: { id: newChunkId() }, prompt: "" });
        selected = chunks.length - 1;
        writeBack();
        renderAll();
        promptInput.focus();
        announce(`Added continuation clip #${chunks.length}`);
    });

    addCutBtn.addEventListener("click", () => {
        chunks.push({ directives: { id: newChunkId(), cut: true }, prompt: "" });
        selected = chunks.length - 1;
        writeBack();
        renderAll();
        promptInput.focus();
        announce(`Added hard cut clip #${chunks.length}`);
    });

    dupBtn.addEventListener("click", () => {
        const src = chunks[selected];
        if (!src) return;
        const copyDir = { ...(src.directives || {}), id: newChunkId() };
        delete copyDir.take;
        chunks.splice(selected + 1, 0, { directives: copyDir, prompt: src.prompt || "" });
        selected += 1;
        writeBack();
        renderAll();
        announce(`Duplicated clip as #${selected + 1}`);
    });

    cutToggleBtn.addEventListener("click", () => {
        if (selected === 0) return;
        const d = chunks[selected].directives;
        if (d.cut) delete d.cut; else d.cut = true;
        writeBack();
        renderAll();
    });

    lockToggleBtn.addEventListener("click", () => {
        const d = chunks[selected].directives;
        if (d.lock) delete d.lock; else d.lock = true;
        writeBack();
        renderAll();
    });

    moveLeftBtn.addEventListener("click", () => {
        if (moveLeftBtn.getAttribute("aria-disabled") === "true" || selected <= 0) return;
        [chunks[selected - 1], chunks[selected]] = [chunks[selected], chunks[selected - 1]];
        selected -= 1;
        delete chunks[0].directives.cut;
        delete chunks[0].directives.anchor_reset;
        writeBack();
        renderAll();
    });

    moveRightBtn.addEventListener("click", () => {
        if (moveRightBtn.getAttribute("aria-disabled") === "true" || selected >= chunks.length - 1) return;
        [chunks[selected + 1], chunks[selected]] = [chunks[selected], chunks[selected + 1]];
        selected += 1;
        delete chunks[0].directives.cut;
        delete chunks[0].directives.anchor_reset;
        writeBack();
        renderAll();
    });

    delBtn.addEventListener("click", () => {
        if (delBtn.getAttribute("aria-disabled") === "true" || chunks.length <= 1) return;
        chunks.splice(selected, 1);
        selected = Math.max(0, Math.min(chunks.length - 1, selected));
        delete chunks[0].directives.cut;
        delete chunks[0].directives.anchor_reset;
        writeBack();
        renderAll();
    });

    const bindDirective = (input, key) => {
        const handler = () => {
            const val = input.value.trim();
            if (!val) delete chunks[selected].directives[key];
            else chunks[selected].directives[key] = val;
            if (key === "seconds") delete chunks[selected].directives.frames;
            writeBack();
            const lay = computeLayout();
            updateDerivedUI(lay);
            renderTimeline(lay);
            renderEditor(lay);
        };
        input.addEventListener(input.tagName === "SELECT" ? "change" : "input", handler);
    };

    bindDirective(secInput, "seconds");
    bindDirective(seedInput, "seed");
    bindDirective(modeSelect, "mode");
    bindDirective(histInput, "history");
    bindDirective(stepsInput, "steps");
    bindDirective(denoiseInput, "denoise");
    bindDirective(speakerInput, "speaker");
    bindDirective(muteAudioInput, "mute_audio");

    seedRollBtn.addEventListener("click", () => {
        const nextSeed = Math.floor(Math.random() * 1125899906842624);
        chunks[selected].directives.seed = String(nextSeed);
        seedInput.value = String(nextSeed);
        writeBack();
        renderAll();
    });

    silentCheck.addEventListener("change", () => {
        if (silentCheck.checked) chunks[selected].directives.silent = true;
        else delete chunks[selected].directives.silent;
        writeBack();
        renderAll();
    });

    anchorResetCheck.addEventListener("change", () => {
        if (anchorResetCheck.checked) chunks[selected].directives.anchor_reset = true;
        else delete chunks[selected].directives.anchor_reset;
        writeBack();
        renderAll();
    });

    clearOvrBtn.addEventListener("click", () => {
        const d = chunks[selected].directives;
        const kept = { id: d.id };
        if (d.cut) kept.cut = true;
        if (d.take) kept.take = d.take;
        if (d.first_frame) kept.first_frame = d.first_frame;
        if (d.last_frame) kept.last_frame = d.last_frame;
        if (d.clip) { kept.clip = d.clip; kept.clip_role = d.clip_role; }
        chunks[selected].directives = kept;
        writeBack();
        renderAll();
    });

    promptInput.addEventListener("input", () => {
        chunks[selected].prompt = promptInput.value;
        writeBack();
        renderTimeline(computeLayout());
    });

    const syncFromRaw = () => {
        chunks = parseChunks(rawArea.value);
        seqW.value = rawArea.value;
        node.setDirtyCanvas?.(true, true);
        renderAll();
    };
    rawArea.addEventListener("input", syncFromRaw);
    rawArea.addEventListener("change", syncFromRaw);

    autoSeedBtn.addEventListener("click", () => {
        autoRollSeed = !autoRollSeed;
        autoSeedBtn.setAttribute("aria-pressed", String(autoRollSeed));
    });

    runPrimaryBtn.addEventListener("click", () => {
        const mode = runPrimaryBtn.dataset.mode || "keep_existing";
        queueWithMode(mode);
    });
    retakeBtn.addEventListener("click", () => queueWithMode("retake_single", { rollSeedForSelected: autoRollSeed }));
    cascadeBtn.addEventListener("click", () => queueWithMode("retake_cascade"));
    forceAllBtn.addEventListener("click", () => queueWithMode("force_all"));
    assembleBtn.addEventListener("click", () => queueWithMode("assemble_only"));
    refreshManifestBtn.addEventListener("click", () => refreshManifest());

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const res = origOnConfigure?.apply(this, args);
        if (!syncingFromUI) syncAllFromNode();
        return res;
    };

    const origOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const res = origOnConnectionsChange?.apply(this, args);
        if (!syncingFromUI) syncAllFromNode();
        return res;
    };

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message, ...rest) {
        const res = origOnExecuted?.apply(this, [message, ...rest]);
        const payload = message?.continuum?.[0];
        if (payload && typeof payload === "object") {
            timelineManifest = payload;
            activeVideoSrc = "";
            renderAll();
        } else {
            scheduleManifestRefresh();
        }
        return res;
    };

    // Prevent LiteGraph from capturing clicks or hijacking keyboard shortcuts.
    for (const evName of ["pointerdown", "mousedown", "touchstart", "dblclick"]) {
        root.addEventListener(evName, (event) => { event.stopPropagation(); });
    }
    root.addEventListener("keydown", (event) => {
        const tag = event.target?.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
            event.stopPropagation();
        }
    });
    root.addEventListener("wheel", (event) => {
        const scrollable = event.target?.closest?.(".tela-director-panels, .tela-tl-viewport, .tela-takes-strip, textarea");
        if (scrollable) event.stopPropagation();
    }, { passive: true });

    node.addDOMWidget("tela_director_ui", "custom", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 520,
    });

    syncAllFromNode();

    const curW = Math.max(node.size?.[0] || 0, 700);
    const curH = Math.max(node.size?.[1] || 0, 740);
    node.setSize?.([curW, curH]);
    node.__telaDirectorUI = true;
}

app.registerExtension({
    name: "Mie.Tela.ContinuumDirector",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const res = created?.apply(this, args);
            attachDirectorUI(this);
            return res;
        };
    },
});
