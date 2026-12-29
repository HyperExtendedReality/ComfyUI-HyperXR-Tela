import { app } from "../../scripts/app.js";

const compressed = v => v("mode") === "compressed" || v("multi_ref_mode") === "merge";

// Each layout names the widget that picks Auto, the value older workflows ran with, and the
// detail widgets grouped into sections. Only one section shows at a time.
const LAYOUTS = {
    MieTelaCreateRefMod: {
        mode: "preset", legacy: "manual",
        compact: ["identity_hq", "identity_compact"],
        migrate: { auto: "identity_hq" },
        sections: {
            "Images": ["retention", "megapixels", "auto_optimize_images", "multi_ref_mode", "dtype"],
            "Size": ["mode", "pool_size", "refinement_steps", "max_tokens", "budget_policy"],
            "Video": ["dedup_threshold", "multiplier", "align_causal_frames", "motion_only"],
            "Strength Curve": ["curve", "curve_direction", "curve_shape", "curve_value"],
        },
        // Values each preset sets by itself.
        fixed: {
            style_compact: ["mode", "pool_size", "refinement_steps"],
            motion_sequence: ["mode", "pool_size", "refinement_steps", "dedup_threshold", "align_causal_frames"],
        },
        when: {
            pool_size: compressed, refinement_steps: compressed,
            budget_policy: v => v("max_tokens") > 0,
            curve: v => v("curve_direction") === "inherit",
            curve_shape: v => v("curve_direction") !== "inherit",
            curve_value: v => v("curve_direction") !== "inherit",
        },
        // Shown in every mode, once any matching socket is connected.
        sockets: {
            max_seconds: ["reference_audio", "reference_video"],
            max_frames: "reference_video",
            background_retention: "mask",
        },
    },
    MieTelaRefModOptions: {
        mode: "tuning", legacy: "custom",
        sections: {
            "Strength": ["components", "visual_strength", "audio_strength", "retention", "override_saved_config"],
            "Budget": ["latent_scale", "max_total_tokens", "budget_policy", "scramble_seed", "scramble_keep"],
            "Frame Curve": ["curve_direction", "curve_shape", "curve_value"],
            "Step Curve": ["step_curve_direction", "step_curve_shape", "step_curve_value"],
        },
        when: {
            visual_strength: v => v("components") !== "audio",
            audio_strength: v => v("components") !== "visual",
            budget_policy: v => v("max_total_tokens") > 0,
            scramble_keep: v => v("scramble_seed") >= 0,
            curve_shape: v => v("curve_direction") !== "inherit",
            curve_value: v => v("curve_direction") !== "inherit",
            step_curve_shape: v => v("step_curve_direction") !== "inherit",
            step_curve_value: v => v("step_curve_direction") !== "inherit",
        },
    },
    MieTelaFaceRefineSettings: {
        mode: "tuning", legacy: "custom",
        sections: {
            "Detection": ["detector", "confidence", "detection_quality", "fallback_detector", "min_face_frames", "max_faces"],
            "Sampling": ["canvas_size", "steps", "auto_denoise", "padding", "smooth_window", "vae_roundtrip_cancel",
                "face_spectral", "face_step_cache"],
            "Mask": ["paste_region", "mask_preset", "mask_dilation", "mask_grow_percent", "feather", "feather_percent",
                "colour_match", "blend_mode", "blend"],
            "RefMods": ["use_pipeline_refmods", "identity_match", "refmod_max_blocks", "refmod_scale", "refmod_max_tokens"],
        },
        when: {
            mask_preset: v => v("paste_region") === "face_semantic",
            mask_dilation: v => !(v("mask_grow_percent") > 0),
            feather: v => !(v("feather_percent") > 0),
        },
    },
};

function setupLayout(node, layout) {
    const field = name => node.widgets?.find(w => w.name === name);
    const mode = field(layout.mode);
    if (!mode) return;
    const value = name => field(name)?.value;
    const linked = name => node.inputs?.some(p => p.name === name && p.link != null);
    const names = Object.keys(layout.sections);
    const details = Object.values(layout.sections).flat();
    // Display state only. It is never saved, so published widget positions stay the same.
    const section = node.addWidget("combo", "settings_section", names[0], () => refresh(), { values: names, serialize: false });
    section.serialize = false;
    section.label = "Show";

    function refresh() {
        const compactModes = layout.compact ?? ["auto"];
        const compact = compactModes.includes(mode.value);
        const fixed = layout.fixed?.[mode.value] ?? [];
        section.hidden = compact;
        for (const name of details) {
            const widget = field(name);
            if (!widget) continue;
            const wanted = !compact && layout.sections[section.value].includes(name) && !fixed.includes(name)
                && (layout.when?.[name]?.(value) ?? true);
            widget.hidden = !wanted && !linked(name);
        }
        for (const [name, socket] of Object.entries(layout.sockets ?? {})) {
            const widget = field(name);
            const sockets = Array.isArray(socket) ? socket : [socket];
            if (widget) widget.hidden = !sockets.some(linked) && !linked(name);
        }
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }

    function after(target, key) {
        const previous = target[key];
        target[key] = function (...args) {
            const result = previous?.apply(this, args);
            refresh();
            return result;
        };
    }
    for (const name of [layout.mode, ...details]) if (field(name)) after(field(name), "callback");
    after(node, "onConnectionsChange");

    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        const saved = args[0];
        if (saved?.widgets_values || saved?.widgets_values_named) {
            // Workflows saved before this control existed keep the settings they were made with.
            const raw = saved.widgets_values_named?.[layout.mode] ??
                (Array.isArray(saved.widgets_values) ? saved.widgets_values[node.widgets.indexOf(mode)] : saved.widgets_values?.[layout.mode]);
            const stored = layout.migrate?.[raw] ?? raw;
            mode.value = mode.options.values.includes(stored) ? stored : layout.legacy;
        }
        refresh();
        return result;
    };
    refresh();
}

app.registerExtension({
    name: "Mie.TelaCompactSettings",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const layout = LAYOUTS[nodeData.name];
        if (!layout) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            setupLayout(this, layout);
            return result;
        };
    },
});
