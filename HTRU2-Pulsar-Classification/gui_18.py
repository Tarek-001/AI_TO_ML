import csv
import ctypes
from datetime import datetime
import math
import pickle
import random
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import winsound
except ImportError:
    winsound = None


def enable_high_dpi() -> None:
    """Enable native Windows High-DPI rendering so fonts and widgets stay crisp."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


FEATURES_LEFT = [
    ("Mean_IP", "Mean of Integrated Profile", "Mean_IP", (5.8125, 192.6172)),
    ("Std_IP", "Std. Dev. of Integrated Profile", "Std_IP", (24.7720, 98.7789)),
    ("Kurtosis_IP", "Excess Kurtosis of Profile", "Kurtosis_IP", (-1.8760, 8.0695)),
    ("Skewness_IP", "Skewness of Integrated Profile", "Skewness_IP", (-1.7919, 68.1016)),
]

FEATURES_RIGHT = [
    ("Mean_DMSNR", "Mean of DM-SNR Curve", "Mean_DMSNR", (0.2132, 223.3921)),
    ("Std_DMSNR", "Std. Dev. of DM-SNR Curve", "Std_DMSNR", (7.3704, 110.6422)),
    ("Kurtosis_DMSNR", "Excess Kurtosis of DM-SNR", "Kurtosis_DMSNR", (-3.1393, 34.5398)),
    ("Skewness_DMSNR", "Skewness of DM-SNR Curve", "Skewness_DMSNR", (-1.9770, 1191.0009)),
]

ALL_FEATURES = FEATURES_LEFT + FEATURES_RIGHT

SAMPLE_PULSAR = [48.3672, 30.0577, 4.5009, 27.9179, 69.8386, 74.1808, 0.7406, -0.6060]
SAMPLE_NON_PULSAR = [135.7500, 44.2327, -0.0188, 0.2274, 2.4189, 13.7250, 9.4362, 123.4651]

THEMES = {
    "light": {
        "bg": "#F1F5F9",
        "card_bg": "#FFFFFF",
        "card_border": "#CBD5E1",
        "heading": "#133A63",
        "text": "#1E293B",
        "muted": "#64748B",
        "subtext": "#475569",
        "entry_bg": "#FFFFFF",
        "entry_fg": "#0F172A",
        "slider_trough": "#E2E8F0",
        "btn_sec_bg": "#E2E8F0",
        "btn_sec_fg": "#1E293B",
        "btn_sec_act": "#CBD5E1",
        "plot_bg": "#F8FAFC",
        "plot_grid": "#E2E8F0",
        "tree_bg": "#FFFFFF",
        "tree_fg": "#1E293B",
        "tree_head_bg": "#E2E8F0",
        "tree_head_fg": "#0F172A",
        "tree_sel_bg": "#DBEAFE",
        "tree_sel_fg": "#1E3A8A",
    },
    "dark": {
        "bg": "#050B18",
        "card_bg": "#0B162C",
        "card_border": "#1E3A5F",
        "heading": "#38BDF8",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "subtext": "#CBD5E1",
        "entry_bg": "#0F213E",
        "entry_fg": "#F8FAFC",
        "slider_trough": "#1E293B",
        "btn_sec_bg": "#162642",
        "btn_sec_fg": "#E2E8F0",
        "btn_sec_act": "#1E3A5F",
        "plot_bg": "#071022",
        "plot_grid": "#162642",
        "tree_bg": "#0B162C",
        "tree_fg": "#E2E8F0",
        "tree_head_bg": "#132544",
        "tree_head_fg": "#38BDF8",
        "tree_sel_bg": "#1D4ED8",
        "tree_sel_fg": "#FFFFFF",
    },
}


class PulsarClassifierApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HTRU2 Pulsar Star Classifier — CAI3101")
        self.root.resizable(True, True)

        # Synchronize Tk internal DPI scaling with actual physical monitor DPI
        self.dpi = float(self.root.winfo_fpixels("1i"))
        self.ui_scale = max(1.0, self.dpi / 96.0)
        try:
            self.root.tk.call("tk", "scaling", self.dpi / 72.0)
        except tk.TclError:
            pass

        self.base_dir = Path(__file__).resolve().parent
        self.available_models = self._discover_models()
        self.current_model_path: Path = self.available_models[0]

        self.model = None
        self.scaler = None
        self.model_label = ""
        self._load_model_artifact(self.current_model_path)

        self._dataset_rows: list[tuple[int, list[float], int | None]] | None = None
        self._dataset_stats: tuple[np.ndarray, np.ndarray] | None = None
        self._hard_case_cache: list[tuple[int, list[float], int]] | None = None
        self._pca_cache: dict | None = None
        self._eval_cache: dict | None = None

        self.entries: dict[str, tk.Entry] = {}
        self.sliders: dict[str, tk.Scale] = {}
        self.z_badges: dict[str, tk.Label] = {}
        self._syncing_slider = False
        self._slider_target_vals: dict[str, float] = {}
        # Time until which a slider move is treated as a real user action (see _mark_slider_touched).
        self._slider_touch_until: dict[str, float] = {}
        # Last text we know each entry box holds, so key-releases that don't change it are ignored.
        self._entry_text_cache: dict[str, str] = {}
        self._type_predict_after_id: str | None = None

        self.history_records: list[dict] = []
        self.current_actual_label: int | None = None
        self.current_source_note: str | None = None
        self.last_prediction_summary: dict | None = None

        self.active_page = "classifier"
        self.theme_name = "light"
        self.audio_enabled = False

        # Animation state for the About / Pulsar Physics page
        self._anim_running = False
        self._anim_paused = False
        self._anim_after_id: str | None = None
        self._pulsar_angle = 0.35
        self._pulse_history: list[float] = [0.0] * 120
        self._dm_history: list[float] = [0.0] * 120
        self._bg_stars: list[list[float]] = []
        self._shooting_stars: list[list[float]] = []
        self._wave_rings: list[list[float]] = []
        self._about_topic_idx = 0
        self._sim_speed = 1.0
        self._sim_tilt_deg = 42.0
        self._sim_dm = 75.0

        self._theme_widgets: list[tuple[tk.Widget, str, str]] = []

        self._setup_styles()
        self._build_ui()
        self._bind_shortcuts()

        self._ensure_dataset_loaded()
        self._prepare_pca_projection()
        self.apply_theme("light")
        self.load_sample(SAMPLE_PULSAR, actual_label=1, source_note="Preset Pulsar Sample")

    def _s(self, px: float) -> int:
        """Scale pixel dimensions proportionally on High-DPI displays."""
        return int(round(px * self.ui_scale))

    def _reg_theme(self, widget: tk.Widget, prop: str, role: str) -> tk.Widget:
        self._theme_widgets.append((widget, prop, role))
        return widget

    def _discover_models(self) -> list[Path]:
        pkls = sorted(self.base_dir.glob("*.pkl"))
        best = self.base_dir / "best_model.pkl"
        if best in pkls:
            pkls.remove(best)
            pkls.insert(0, best)
        if not pkls:
            messagebox.showerror(
                "Model Not Found",
                "Could not find best_model.pkl in this folder.\n"
                "Run pulsar_classification.ipynb first to export the trained model.",
            )
            raise FileNotFoundError(f"No .pkl files found in {self.base_dir}")
        return pkls

    def _load_model_artifact(self, model_path: Path) -> None:
        with open(model_path, "rb") as f:
            artifact = pickle.load(f)

        scaler = None
        label = None

        if isinstance(artifact, dict):
            model = (
                artifact.get("model")
                or artifact.get("best_model")
                or artifact.get("estimator")
                or artifact.get("classifier")
                or artifact.get("pipeline")
            )
            scaler = artifact.get("scaler")
            label = artifact.get("model_name") or artifact.get("name")
        else:
            model = artifact

        if label is None:
            cls_name = type(model).__name__
            if hasattr(model, "named_steps"):
                step_names = [type(s).__name__ for s in model.named_steps.values()]
                label = " + ".join(step_names)
            elif cls_name == "KNeighborsClassifier":
                k = getattr(model, "n_neighbors", "?")
                label = f"KNN (K = {k})" + (" with StandardScaler" if scaler is not None else "")
            else:
                label = cls_name + (" with StandardScaler" if scaler is not None else "")

        self.model = model
        self.scaler = scaler
        self.model_label = label
        self.current_model_path = model_path
        self._hard_case_cache = None
        self._eval_cache = None

    def _ensure_dataset_loaded(self) -> list[tuple[int, list[float], int | None]]:
        if self._dataset_rows is not None:
            return self._dataset_rows

        csv_path = self.base_dir / "HTRU_2.csv"
        parsed: list[tuple[int, list[float], int | None]] = []

        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                data_row_num = 0
                for idx, row in enumerate(reader):
                    if not row or len(row) < 8:
                        continue
                    try:
                        feats = [float(val.strip()) for val in row[:8]]
                    except ValueError:
                        if idx == 0:
                            continue
                        raise
                    data_row_num += 1
                    target = (
                        int(float(row[8].strip()))
                        if len(row) > 8 and row[8].strip() != ""
                        else None
                    )
                    parsed.append((data_row_num, feats, target))

        self._dataset_rows = parsed
        if parsed:
            mat = np.array([r[1] for r in parsed], dtype=float)
            means = mat.mean(axis=0)
            stds = np.where(mat.std(axis=0) == 0, 1.0, mat.std(axis=0))
            self._dataset_stats = (means, stds)

        return parsed

    def _get_means_stds(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.scaler is not None and hasattr(self.scaler, "mean_") and hasattr(self.scaler, "scale_"):
            return np.asarray(self.scaler.mean_, dtype=float), np.asarray(self.scaler.scale_, dtype=float)
        if hasattr(self.model, "named_steps"):
            for step in self.model.named_steps.values():
                if hasattr(step, "mean_") and hasattr(step, "scale_"):
                    return np.asarray(step.mean_, dtype=float), np.asarray(step.scale_, dtype=float)
        return self._dataset_stats

    def _prepare_pca_projection(self) -> None:
        if self._pca_cache is not None:
            return
        rows = self._ensure_dataset_loaded()
        stats = self._get_means_stds()
        if not rows or stats is None:
            return

        means, stds = stats
        mat = np.array([r[1] for r in rows], dtype=float)
        labels = np.array([r[2] if r[2] is not None else 0 for r in rows], dtype=int)
        X_std = (mat - means) / stds

        # Fast 2D PCA via SVD
        _, _, Vt = np.linalg.svd(X_std, full_matrices=False)
        components = Vt[:2].T  # shape (8, 2)
        proj = X_std @ components

        rng = np.random.default_rng(42)
        idx0 = np.where(labels == 0)[0]
        idx1 = np.where(labels == 1)[0]
        sel0 = rng.choice(idx0, size=min(420, len(idx0)), replace=False) if len(idx0) else np.array([], dtype=int)
        sel1 = rng.choice(idx1, size=min(260, len(idx1)), replace=False) if len(idx1) else np.array([], dtype=int)
        sel = np.concatenate([sel0, sel1])

        pts = proj[sel]
        pts_lbl = labels[sel]

        x_min, x_max = float(np.percentile(proj[:, 0], 0.5)), float(np.percentile(proj[:, 0], 99.5))
        y_min, y_max = float(np.percentile(proj[:, 1], 0.5)), float(np.percentile(proj[:, 1], 99.5))

        self._pca_cache = {
            "means": means,
            "stds": stds,
            "components": components,
            "pts": pts,
            "labels": pts_lbl,
            "bounds": (x_min, x_max, y_min, y_max),
        }

    def _setup_styles(self) -> None:
        self.ttk_style = ttk.Style()
        try:
            self.ttk_style.theme_use("clam")
        except tk.TclError:
            pass
        self._apply_ttk_theme("light")

    def _apply_ttk_theme(self, mode: str) -> None:
        t = THEMES[mode]
        self.ttk_style.configure(
            "History.Treeview",
            background=t["tree_bg"],
            foreground=t["tree_fg"],
            fieldbackground=t["tree_bg"],
            rowheight=self._s(22),
            font=("Segoe UI", 8),
            borderwidth=0,
        )
        self.ttk_style.configure(
            "History.Treeview.Heading",
            background=t["tree_head_bg"],
            foreground=t["tree_head_fg"],
            font=("Segoe UI", 8, "bold"),
            relief="flat",
        )
        self.ttk_style.map(
            "History.Treeview",
            background=[("selected", t["tree_sel_bg"])],
            foreground=[("selected", t["tree_sel_fg"])],
        )

    def _build_ui(self) -> None:
        # 1. Shared Top Navigation & Header Banner
        header = tk.Frame(self.root, bg="#0B2545", padx=self._s(20), pady=self._s(12))
        header.pack(fill="x")

        header_left = tk.Frame(header, bg="#0B2545")
        header_left.pack(side="left", fill="x", expand=True)

        tk.Label(
            header_left,
            text="HTRU2 Pulsar Star Classifier",
            font=("Segoe UI", 15, "bold"),
            fg="#FFFFFF",
            bg="#0B2545",
            anchor="w",
        ).pack(fill="x")

        self.subtitle_label = tk.Label(
            header_left,
            text=f"Loaded Model: {self.model_label}   |   8 Continuous Signal Features",
            font=("Segoe UI", 8),
            fg="#CBD5E1",
            bg="#0B2545",
            anchor="w",
        )
        self.subtitle_label.pack(fill="x", pady=(self._s(2), 0))

        header_right = tk.Frame(header, bg="#0B2545")
        header_right.pack(side="right", anchor="e")

        # Top row: 3 Page Tabs + Theme & Audio Toggles
        nav_row = tk.Frame(header_right, bg="#0B2545")
        nav_row.pack(anchor="e")

        nav_pills = tk.Frame(nav_row, bg="#071930", padx=self._s(3), pady=self._s(3))
        nav_pills.pack(side="left", padx=(0, self._s(8)))

        self.nav_classifier_btn = tk.Button(
            nav_pills,
            text="Signal Classifier",
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            bd=0,
            padx=self._s(10),
            pady=self._s(4),
            cursor="hand2",
            command=lambda: self.switch_page("classifier"),
        )
        self.nav_classifier_btn.pack(side="left", padx=(0, self._s(2)))

        self.nav_perf_btn = tk.Button(
            nav_pills,
            text="Model Performance",
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            bd=0,
            padx=self._s(10),
            pady=self._s(4),
            cursor="hand2",
            command=lambda: self.switch_page("performance"),
        )
        self.nav_perf_btn.pack(side="left", padx=(0, self._s(2)))

        self.nav_about_btn = tk.Button(
            nav_pills,
            text="✦ What is a Pulsar?",
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            bd=0,
            padx=self._s(10),
            pady=self._s(4),
            cursor="hand2",
            command=lambda: self.switch_page("about"),
        )
        self.nav_about_btn.pack(side="left")

        # Observatory Dark Mode Toggle & Pulsar Audio Beacon Toggle
        self.theme_btn = tk.Button(
            nav_row,
            text="☾ Observatory Dark",
            font=("Segoe UI", 8, "bold"),
            bg="#133A63",
            fg="#E2E8F0",
            activebackground="#1E40AF",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(9),
            pady=self._s(5),
            cursor="hand2",
            command=self.toggle_theme,
        )
        self.theme_btn.pack(side="left", padx=(0, self._s(4)))

        self.audio_btn = tk.Button(
            nav_row,
            text="🔇 Beacon: OFF",
            font=("Segoe UI", 8, "bold"),
            bg="#133A63",
            fg="#94A3B8",
            activebackground="#1E40AF",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(9),
            pady=self._s(5),
            cursor="hand2",
            command=self.toggle_audio,
        )
        self.audio_btn.pack(side="left")

        # Bottom header row: Model Switcher + Shortcuts
        sub_right = tk.Frame(header_right, bg="#0B2545")
        sub_right.pack(anchor="e", pady=(self._s(5), 0))

        if len(self.available_models) > 1:
            tk.Label(
                sub_right,
                text="Model:",
                font=("Segoe UI", 8),
                fg="#94A3B8",
                bg="#0B2545",
            ).pack(side="left", padx=(0, self._s(4)))
            self.model_var = tk.StringVar(value=self.current_model_path.name)
            combo = ttk.Combobox(
                sub_right,
                textvariable=self.model_var,
                values=[p.name for p in self.available_models],
                state="readonly",
                width=18,
                font=("Segoe UI", 8),
            )
            combo.pack(side="left", padx=(0, self._s(8)))
            combo.bind("<<ComboboxSelected>>", self._on_model_switched)

        tk.Label(
            sub_right,
            text="Auto-Predict on Type & Sliders  •  Ctrl+R: Random  •  Esc: Clear",
            font=("Segoe UI", 7),
            fg="#93C5FD",
            bg="#133A63",
            padx=self._s(8),
            pady=self._s(2),
        ).pack(side="left")

        # Container holding all 3 switchable pages
        self.page_container = self._reg_theme(tk.Frame(self.root), "bg", "bg")
        self.page_container.pack(fill="both", expand=True)

        self.classifier_page = self._reg_theme(
            tk.Frame(self.page_container, padx=self._s(16), pady=self._s(10)), "bg", "bg"
        )
        self.performance_page = self._reg_theme(
            tk.Frame(self.page_container, padx=self._s(18), pady=self._s(12)), "bg", "bg"
        )
        self.about_page = tk.Frame(self.page_container, bg="#050B18")

        self._build_classifier_page(self.classifier_page)
        self._build_performance_page(self.performance_page)
        self._build_about_page(self.about_page)

        self.switch_page("classifier")

    def switch_page(self, page_name: str) -> None:
        self.active_page = page_name
        self.classifier_page.pack_forget()
        self.performance_page.pack_forget()
        self.about_page.pack_forget()

        inactive = {"bg": "#071930", "fg": "#94A3B8", "activebackground": "#133A63"}
        self.nav_classifier_btn.configure(**inactive)
        self.nav_perf_btn.configure(**inactive)
        self.nav_about_btn.configure(**inactive)

        if page_name == "classifier":
            self.classifier_page.pack(fill="both", expand=True)
            self.nav_classifier_btn.configure(bg="#2563EB", fg="#FFFFFF", activebackground="#1D4ED8")
            self._stop_pulsar_animation()
        elif page_name == "performance":
            self.performance_page.pack(fill="both", expand=True)
            self.nav_perf_btn.configure(bg="#7C3AED", fg="#FFFFFF", activebackground="#6D28D9")
            self._stop_pulsar_animation()
            self._refresh_performance_dashboard()
        else:
            self.about_page.pack(fill="both", expand=True)
            self.nav_about_btn.configure(bg="#EA580C", fg="#FFFFFF", activebackground="#C2410C")
            self._start_pulsar_animation()

    def toggle_theme(self) -> None:
        next_mode = "dark" if self.theme_name == "light" else "light"
        self.apply_theme(next_mode)

    def apply_theme(self, mode: str) -> None:
        self.theme_name = mode
        t = THEMES[mode]
        self.root.configure(bg=t["bg"])
        self._apply_ttk_theme(mode)

        for widget, prop, role in self._theme_widgets:
            try:
                widget.configure(**{prop: t[role]})
            except tk.TclError:
                pass

        for entry in self.entries.values():
            entry.configure(fg=t["entry_fg"], insertbackground=t["entry_fg"])

        for slider in self.sliders.values():
            slider.configure(bg=t["card_bg"], troughcolor=t["slider_trough"])

        if mode == "dark":
            self.theme_btn.configure(text="☀ Light Mode", bg="#1E3A8A", fg="#FFFFFF")
        else:
            self.theme_btn.configure(text="☾ Observatory Dark", bg="#133A63", fg="#E2E8F0")

        self._refresh_all_field_visuals()
        if hasattr(self, "result_box"):
            if self.last_prediction_summary is not None:
                self.predict(play_sound=False, log_history=False)
            else:
                self.clear_fields()
        if hasattr(self, "waveform_canvas"):
            self._redraw_telemetry_plots()
        if self.active_page == "performance" and self._eval_cache is not None:
            self._draw_performance_visuals()

    def toggle_audio(self) -> None:
        self.audio_enabled = not self.audio_enabled
        if self.audio_enabled:
            self.audio_btn.configure(text="🔊 Beacon: ON", bg="#065F46", fg="#ECFDF5")
            self._play_pulsar_beacon(is_pulsar=True)
        else:
            self.audio_btn.configure(text="🔇 Beacon: OFF", bg="#133A63", fg="#94A3B8")

    def _play_pulsar_beacon(self, is_pulsar: bool) -> None:
        if not self.audio_enabled or winsound is None:
            return

        def _beep_worker():
            try:
                if is_pulsar:
                    winsound.Beep(980, 55)
                    winsound.Beep(1320, 75)
                else:
                    winsound.Beep(360, 50)
            except Exception:
                pass

        threading.Thread(target=_beep_worker, daemon=True).start()

    # =========================================================================
    # PAGE 1: MAIN CLASSIFIER + WHAT-IF SLIDERS + LIVE TELEMETRY PLOTS
    # =========================================================================
    def _build_classifier_page(self, body: tk.Frame) -> None:
        main_split = self._reg_theme(tk.Frame(body), "bg", "bg")
        main_split.pack(fill="both", expand=True)

        # Left column: 8 Features + What-If Sliders, Toolbar, Result Banner, History Log
        left_col = self._reg_theme(tk.Frame(main_split), "bg", "bg")
        left_col.pack(side="left", fill="both", expand=True, padx=(0, self._s(10)))

        # Right column: Live Signal Waveforms + 2D PCA Cluster Map
        right_col = self._reg_theme(tk.Frame(main_split), "bg", "bg")
        right_col.pack(side="right", fill="y")

        # Feature Panels (2 columns inside left_col)
        panels_frame = self._reg_theme(tk.Frame(left_col), "bg", "bg")
        panels_frame.pack(fill="x")
        panels_frame.columnconfigure(0, weight=1)
        panels_frame.columnconfigure(1, weight=1)

        self._build_feature_card(
            panels_frame,
            title="Integrated Pulse Profile (Features 1–4)",
            features=FEATURES_LEFT,
            column=0,
            padx=(0, self._s(6)),
        )
        self._build_feature_card(
            panels_frame,
            title="DM-SNR Curve (Features 5–8)",
            features=FEATURES_RIGHT,
            column=1,
            padx=(self._s(6), 0),
        )

        # Toolbar
        toolbar = self._reg_theme(tk.Frame(left_col), "bg", "bg")
        toolbar.pack(fill="x", pady=(self._s(9), self._s(8)))

        btn_base = {
            "font": ("Segoe UI", 8, "bold"),
            "relief": "flat",
            "bd": 0,
            "padx": self._s(8),
            "pady": self._s(5),
            "cursor": "hand2",
        }

        b_p1 = self._reg_theme(
            self._reg_theme(
                tk.Button(
                    toolbar,
                    text="Preset (1)",
                    command=lambda: self.load_sample(SAMPLE_PULSAR, actual_label=1, source_note="Preset Pulsar Sample"),
                    **btn_base,
                ),
                "bg",
                "btn_sec_bg",
            ),
            "fg",
            "btn_sec_fg",
        )
        b_p1.pack(side="left", padx=(0, self._s(3)))

        b_p0 = self._reg_theme(
            self._reg_theme(
                tk.Button(
                    toolbar,
                    text="Preset (0)",
                    command=lambda: self.load_sample(
                        SAMPLE_NON_PULSAR, actual_label=0, source_note="Preset Non-Pulsar Sample"
                    ),
                    **btn_base,
                ),
                "bg",
                "btn_sec_bg",
            ),
            "fg",
            "btn_sec_fg",
        )
        b_p0.pack(side="left", padx=(0, self._s(6)))

        tk.Button(
            toolbar,
            text="Random Any",
            bg="#DBEAFE",
            fg="#1E3A8A",
            activebackground="#BFDBFE",
            command=lambda: self.load_random_sample(target_filter=None),
            **btn_base,
        ).pack(side="left", padx=(0, self._s(3)))

        tk.Button(
            toolbar,
            text="Random Pulsar",
            bg="#FFEDD5",
            fg="#9A3412",
            activebackground="#FED7AA",
            command=lambda: self.load_random_sample(target_filter=1),
            **btn_base,
        ).pack(side="left", padx=(0, self._s(3)))

        tk.Button(
            toolbar,
            text="Random Noise",
            bg="#E0F2FE",
            fg="#075985",
            activebackground="#BAE6FD",
            command=lambda: self.load_random_sample(target_filter=0),
            **btn_base,
        ).pack(side="left", padx=(0, self._s(3)))

        tk.Button(
            toolbar,
            text="Hard Case",
            bg="#FEF3C7",
            fg="#92400E",
            activebackground="#FDE68A",
            command=self.load_hard_case,
            **btn_base,
        ).pack(side="left", padx=(0, self._s(6)))

        tk.Button(
            toolbar,
            text="Batch CSV...",
            bg="#EDE9FE",
            fg="#5B21B6",
            activebackground="#DDD6FE",
            command=self.run_batch_csv,
            **btn_base,
        ).pack(side="left", padx=(0, self._s(3)))

        tk.Button(
            toolbar,
            text="Snapshot",
            bg="#DCFCE7",
            fg="#166534",
            activebackground="#BBF7D0",
            command=self.save_snapshot,
            **btn_base,
        ).pack(side="left", padx=(0, self._s(3)))

        b_clr = self._reg_theme(
            self._reg_theme(
                tk.Button(toolbar, text="Clear", command=self.clear_fields, **btn_base),
                "bg",
                "btn_sec_bg",
            ),
            "fg",
            "btn_sec_fg",
        )
        b_clr.pack(side="left")

        tk.Button(
            toolbar,
            text="Log & Ping",
            font=("Segoe UI", 8, "bold"),
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(12),
            pady=self._s(5),
            cursor="hand2",
            command=self.log_and_ping,
        ).pack(side="right")

        # Result & Explainability Banner
        self.result_border = tk.Frame(left_col, bg="#CBD5E1", padx=1, pady=1)
        self.result_border.pack(fill="x")

        self.result_box = tk.Frame(self.result_border, bg="#FFFFFF", padx=self._s(12), pady=self._s(8))
        self.result_box.pack(fill="x")

        top_res_row = tk.Frame(self.result_box, bg="#FFFFFF")
        top_res_row.pack(fill="x")

        self.result_title = tk.Label(
            top_res_row,
            text="Ready — Drag sliders, enter values, or click Random",
            font=("Segoe UI", 10, "bold"),
            fg="#1E293B",
            bg="#FFFFFF",
            anchor="w",
        )
        self.result_title.pack(side="left", fill="x", expand=True)

        self.result_badge = tk.Label(
            top_res_row,
            text="",
            font=("Segoe UI", 8, "bold"),
            fg="#1E293B",
            bg="#FFFFFF",
            padx=self._s(7),
            pady=self._s(2),
        )
        self.result_badge.pack(side="right")

        self.conf_row = tk.Frame(self.result_box, bg="#FFFFFF")
        self.conf_row.pack(fill="x", pady=(self._s(3), self._s(1)))

        self.result_conf = tk.Label(
            self.conf_row,
            text="Confidence scores and probability bar will appear here.",
            font=("Segoe UI", 8),
            fg="#475569",
            bg="#FFFFFF",
            anchor="w",
        )
        self.result_conf.pack(side="left")

        self.prob_bar_canvas = tk.Canvas(
            self.conf_row,
            width=self._s(156),
            height=self._s(12),
            bg="#FFFFFF",
            highlightthickness=0,
            bd=0,
        )
        self.prob_bar_canvas.pack(side="left", padx=(self._s(10), 0))

        self.result_explain = tk.Label(
            self.result_box,
            text="",
            font=("Segoe UI", 8),
            fg="#334155",
            bg="#FFFFFF",
            anchor="w",
        )
        self.result_explain.pack(fill="x", pady=(self._s(1), 0))

        self.result_truth = tk.Label(
            self.result_box,
            text="",
            font=("Segoe UI", 8, "bold"),
            fg="#334155",
            bg="#FFFFFF",
            anchor="w",
        )
        self.result_truth.pack(fill="x", pady=(self._s(1), 0))

        # Interactive Session Prediction Log
        hist_outer = self._reg_theme(tk.Frame(left_col, padx=1, pady=1), "bg", "card_border")
        hist_outer.pack(fill="x", pady=(self._s(8), 0))

        hist_card = self._reg_theme(tk.Frame(hist_outer, padx=self._s(9), pady=self._s(6)), "bg", "card_bg")
        hist_card.pack(fill="x")

        hist_header = self._reg_theme(tk.Frame(hist_card), "bg", "card_bg")
        hist_header.pack(fill="x", pady=(0, self._s(4)))

        self._reg_theme(
            self._reg_theme(
                tk.Label(
                    hist_header,
                    text="Session Prediction Log (click any row to reload values)",
                    font=("Segoe UI", 8, "bold"),
                ),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).pack(side="left")

        self._reg_theme(
            self._reg_theme(
                tk.Button(
                    hist_header,
                    text="Clear Log",
                    font=("Segoe UI", 7),
                    relief="flat",
                    padx=self._s(6),
                    pady=self._s(1),
                    cursor="hand2",
                    command=self._clear_history,
                ),
                "bg",
                "btn_sec_bg",
            ),
            "fg",
            "btn_sec_fg",
        ).pack(side="right")

        cols = ("num", "source", "prediction", "confidence", "truth")
        self.history_tree = ttk.Treeview(
            hist_card,
            columns=cols,
            show="headings",
            height=4,
            style="History.Treeview",
        )
        self.history_tree.heading("num", text="#")
        self.history_tree.heading("source", text="Sample Source")
        self.history_tree.heading("prediction", text="Predicted Class")
        self.history_tree.heading("confidence", text="Confidence")
        self.history_tree.heading("truth", text="Ground Truth / Status")

        self.history_tree.column("num", width=self._s(34), anchor="center", stretch=False)
        self.history_tree.column("source", width=self._s(175), anchor="w")
        self.history_tree.column("prediction", width=self._s(155), anchor="w")
        self.history_tree.column("confidence", width=self._s(95), anchor="center")
        self.history_tree.column("truth", width=self._s(175), anchor="w")

        self.history_tree.pack(fill="x")
        self.history_tree.bind("<<TreeviewSelect>>", self._on_history_select)

        # RIGHT TELEMETRY ZONE: Live Waveforms + 2D PCA Cluster Map
        self._build_telemetry_panel(right_col)

    def _build_feature_card(
        self,
        parent: tk.Frame,
        title: str,
        features: list[tuple[str, str, str, tuple[float, float]]],
        column: int,
        padx: tuple[int, int],
    ) -> None:
        outer = self._reg_theme(tk.Frame(parent, padx=1, pady=1), "bg", "card_border")
        outer.grid(row=0, column=column, sticky="nsew", padx=padx)

        card = self._reg_theme(tk.Frame(outer, padx=self._s(11), pady=self._s(8)), "bg", "card_bg")
        card.pack(fill="both", expand=True)
        card.columnconfigure(0, weight=1)

        self._reg_theme(
            self._reg_theme(
                tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), anchor="w"),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, self._s(4)))

        for idx, (key, label_text, short_code, (lo, hi)) in enumerate(features, start=1):
            row_base = idx * 2 - 1
            label_col = self._reg_theme(tk.Frame(card), "bg", "card_bg")
            label_col.grid(row=row_base, column=0, sticky="w", pady=(self._s(2), 0), padx=(0, self._s(6)))

            self._reg_theme(
                self._reg_theme(
                    tk.Label(label_col, text=label_text, font=("Segoe UI", 8, "bold"), anchor="w"),
                    "bg",
                    "card_bg",
                ),
                "fg",
                "text",
            ).pack(anchor="w")

            self._reg_theme(
                self._reg_theme(
                    tk.Label(
                        label_col,
                        text=f"{short_code} [{lo:.1f}..{hi:.1f}]",
                        font=("Segoe UI", 7),
                        anchor="w",
                    ),
                    "bg",
                    "card_bg",
                ),
                "fg",
                "muted",
            ).pack(anchor="w")

            z_badge = tk.Label(
                card,
                text="—",
                width=6,
                font=("Consolas", 8, "bold"),
                fg="#64748B",
                bg="#F8FAFC",
                padx=self._s(3),
                pady=self._s(1),
            )
            z_badge.grid(row=row_base, column=1, sticky="e", padx=(0, self._s(4)), pady=(self._s(2), 0))
            self.z_badges[key] = z_badge

            entry = self._reg_theme(
                tk.Entry(
                    card,
                    width=11,
                    font=("Consolas", 9),
                    justify="right",
                    relief="solid",
                    bd=1,
                ),
                "bg",
                "entry_bg",
            )
            entry.grid(row=row_base, column=2, sticky="e", pady=(self._s(2), 0), ipady=self._s(1))
            entry.bind("<KeyRelease>", lambda _e, k=key: self._on_field_edited(k))
            self.entries[key] = entry

            # Interactive What-If Slider synced with the Entry box
            res = max(0.001, round((hi - lo) / 1000.0, 4))
            slider = tk.Scale(
                card,
                from_=lo,
                to=hi,
                resolution=res,
                orient="horizontal",
                showvalue=False,
                sliderlength=self._s(12),
                width=self._s(6),
                bd=0,
                highlightthickness=0,
                relief="flat",
                cursor="sb_h_double_arrow",
                command=lambda val, k=key: self._on_slider_moved(k, val),
            )
            slider.grid(row=row_base + 1, column=0, columnspan=3, sticky="ew", pady=(self._s(1), self._s(3)))
            self.sliders[key] = slider
            for seq in ("<ButtonPress-1>", "<B1-Motion>", "<MouseWheel>", "<Button-4>", "<Button-5>",
                        "<Left>", "<Right>", "<Up>", "<Down>", "<Prior>", "<Next>", "<Home>", "<End>"):
                slider.bind(seq, lambda _e, k=key: self._mark_slider_touched(k), add="+")

    def _build_telemetry_panel(self, parent: tk.Frame) -> None:
        # Card 1: Reconstructed Signal Waveforms
        wf_outer = self._reg_theme(tk.Frame(parent, padx=1, pady=1), "bg", "card_border")
        wf_outer.pack(fill="x", pady=(0, self._s(8)))

        wf_card = self._reg_theme(tk.Frame(wf_outer, padx=self._s(10), pady=self._s(8)), "bg", "card_bg")
        wf_card.pack(fill="x")

        self._reg_theme(
            self._reg_theme(
                tk.Label(
                    wf_card,
                    text="Live Reconstructed Signal Curves",
                    font=("Segoe UI", 9, "bold"),
                    anchor="w",
                ),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).pack(fill="x", pady=(0, self._s(4)))

        self.waveform_canvas = tk.Canvas(
            wf_card,
            width=self._s(295),
            height=self._s(225),
            highlightthickness=0,
            bd=0,
        )
        self.waveform_canvas.pack()

        # Card 2: 2D PCA Cluster Map
        pca_outer = self._reg_theme(tk.Frame(parent, padx=1, pady=1), "bg", "card_border")
        pca_outer.pack(fill="both", expand=True)

        pca_card = self._reg_theme(tk.Frame(pca_outer, padx=self._s(10), pady=self._s(8)), "bg", "card_bg")
        pca_card.pack(fill="both", expand=True)

        self._reg_theme(
            self._reg_theme(
                tk.Label(
                    pca_card,
                    text="2D PCA Feature Space & Neighbors",
                    font=("Segoe UI", 9, "bold"),
                    anchor="w",
                ),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).pack(fill="x", pady=(0, self._s(4)))

        self.pca_canvas = tk.Canvas(
            pca_card,
            width=self._s(295),
            height=self._s(235),
            highlightthickness=0,
            bd=0,
        )
        self.pca_canvas.pack()

    def _redraw_telemetry_plots(self, current_values: list[float] | None = None, pred_class: int = 1, neighbor_indices=None) -> None:
        if current_values is None:
            current_values = []
            for key, _, _, (lo, hi) in ALL_FEATURES:
                try:
                    current_values.append(float(self.entries[key].get().strip()))
                except Exception:
                    current_values.append((lo + hi) / 2.0)

        t = THEMES[self.theme_name]
        self._draw_waveforms(current_values, pred_class, t)
        self._draw_pca_map(current_values, pred_class, neighbor_indices, t)

    def _draw_waveforms(self, vals: list[float], pred_class: int, t: dict) -> None:
        c = self.waveform_canvas
        c.delete("all")
        c.configure(bg=t["plot_bg"])

        w = int(c["width"])
        h = int(c["height"])
        pad_x = self._s(12)
        half_h = h // 2

        mean_ip, std_ip, kurt_ip, skew_ip = vals[:4]
        mean_dm, std_dm, kurt_dm, skew_dm = vals[4:]

        # --- Top Plot: Integrated Pulse Profile (Features 1-4) ---
        top_y0 = self._s(20)
        top_y1 = half_h - self._s(8)
        c.create_line(pad_x, top_y1, w - pad_x, top_y1, fill=t["plot_grid"])
        c.create_text(
            pad_x,
            self._s(9),
            text="Integrated Pulse Profile (Phase 0.0 → 1.0)",
            fill=t["heading"],
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        )

        n = 110
        xs = np.linspace(0.0, 1.0, n)
        # 1) Std_IP -> pulse width
        width = np.clip(std_ip / 175.0, 0.032, 0.36)
        # 2) Kurtosis_IP -> peak sharpness (high kurtosis = steep needle, negative = broad dome)
        sharpness = np.clip(1.35 + kurt_ip * 0.42, 0.55, 4.8)
        # 3) Skewness_IP -> horizontal lean & trailing tail asymmetry
        asym = float(np.clip(skew_ip / 32.0, -0.55, 0.78))
        center = 0.45 - asym * 0.12

        dist = np.abs(xs - center)
        dist = np.where(xs > center, dist / (1.0 + max(0.0, asym) * 1.4), dist / (1.0 + max(0.0, -asym) * 1.4))
        pulse = np.exp(-((dist / width) ** sharpness))

        # Baseline noise ripple inversely tied to Kurtosis_IP
        ripple_amp = float(np.clip(0.16 - kurt_ip * 0.022, 0.01, 0.22))
        ripple = ripple_amp * (0.5 + 0.5 * np.sin(xs * 28.0 + mean_ip * 0.08))
        sig_ip = pulse + ripple
        sig_ip = sig_ip / max(1e-6, float(np.max(sig_ip)))

        # 4) Mean_IP -> scales pulse amplitude visibly (0.35 to 1.0)
        amp_scale_ip = float(np.clip(0.35 + (mean_ip / 192.6) * 0.65, 0.30, 1.0))
        sig_ip *= amp_scale_ip

        pts_ip = []
        for i in range(n):
            px = pad_x + (i / (n - 1)) * (w - 2 * pad_x)
            py = top_y1 - sig_ip[i] * (top_y1 - top_y0)
            pts_ip.extend([px, py])

        line_color = "#F97316" if pred_class == 1 else "#3B82F6"
        c.create_line(pts_ip, fill=line_color, width=max(2, self._s(2)), smooth=True)

        # --- Bottom Plot: DM-SNR Curve (Features 5-8) ---
        bot_y0 = half_h + self._s(20)
        bot_y1 = h - self._s(8)
        c.create_line(pad_x, bot_y1, w - pad_x, bot_y1, fill=t["plot_grid"])
        c.create_text(
            pad_x,
            half_h + self._s(8),
            text="DM-SNR Curve (Dispersion Measure Sweep)",
            fill=t["heading"],
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        )

        # Map DM sweep across normalized [0, 1] axis so all 4 DM-SNR sliders visibly morph the wave
        u = np.linspace(0.0, 1.0, n)
        # 5) Mean_DMSNR -> shifts peak position across the sweep AND scales SNR height
        peak_u = float(np.clip(0.08 + (mean_dm / 223.4) * 0.82, 0.06, 0.92))
        amp_scale_dm = float(np.clip(0.38 + (mean_dm / 223.4) * 0.62, 0.32, 1.0))

        # 6) Std_DMSNR -> controls curve spread / bandwidth
        spread_u = float(np.clip(0.045 + (std_dm / 110.6) * 0.32, 0.04, 0.40))

        # 7) Kurtosis_DMSNR -> controls peak sharpness (flat-top at -3, razor-sharp spike at +34)
        kurt_shape = float(np.clip(1.4 + kurt_dm * 0.14, 0.45, 5.5))

        # 8) Skewness_DMSNR -> smooth right-tail stretch across full range [-2 .. 1191]
        skew_norm = math.log1p(max(0.0, skew_dm + 2.0)) / math.log1p(1193.0)  # 0.0 .. 1.0
        eff_peak_u = peak_u * (1.0 - 0.65 * skew_norm)
        left_w = spread_u * (1.0 - 0.55 * skew_norm)
        right_w = spread_u * (1.0 + 1.85 * skew_norm)

        du = u - eff_peak_u
        denom = np.where(du >= 0.0, max(0.025, right_w), max(0.02, left_w))
        dm_curve = np.exp(-((np.abs(du) / denom) ** kurt_shape))

        # Add subtle baseline noise when Kurtosis_DMSNR is low/negative
        dm_noise = float(np.clip(0.12 - kurt_dm * 0.004, 0.0, 0.16))
        if dm_noise > 0.005:
            dm_curve = dm_curve + dm_noise * (0.5 + 0.5 * np.cos(u * 24.0))

        dm_curve = (dm_curve / max(1e-6, float(np.max(dm_curve)))) * amp_scale_dm

        pts_dm = []
        for i in range(n):
            px = pad_x + (i / (n - 1)) * (w - 2 * pad_x)
            py = bot_y1 - dm_curve[i] * (bot_y1 - bot_y0)
            pts_dm.extend([px, py])

        dm_color = "#FB923C" if pred_class == 1 else "#38BDF8"
        c.create_line(pts_dm, fill=dm_color, width=max(2, self._s(2)), smooth=True)

    def _draw_pca_map(self, vals: list[float], pred_class: int, neighbor_indices, t: dict) -> None:
        c = self.pca_canvas
        c.delete("all")
        c.configure(bg=t["plot_bg"])

        w = int(c["width"])
        h = int(c["height"])
        pad = self._s(18)

        if self._pca_cache is None:
            c.create_text(
                w // 2,
                h // 2,
                text="Place HTRU_2.csv in folder\nto enable 2D PCA cluster map",
                fill=t["muted"],
                font=("Segoe UI", 8),
                justify="center",
            )
            return

        means = self._pca_cache["means"]
        stds = self._pca_cache["stds"]
        comps = self._pca_cache["components"]
        pts = self._pca_cache["pts"]
        lbls = self._pca_cache["labels"]
        x_min, x_max, y_min, y_max = self._pca_cache["bounds"]

        def to_screen(pc1: float, pc2: float) -> tuple[float, float]:
            nx = (pc1 - x_min) / max(1e-6, (x_max - x_min))
            ny = (pc2 - y_min) / max(1e-6, (y_max - y_min))
            nx = max(0.03, min(0.97, nx))
            ny = max(0.05, min(0.95, ny))
            sx = pad + nx * (w - 2 * pad)
            sy = (h - pad) - ny * (h - 2 * pad)
            return sx, sy

        # Subtle grid crosshair
        c.create_line(pad, h // 2, w - pad, h // 2, fill=t["plot_grid"], dash=(2, 2))
        c.create_line(w // 2, pad, w // 2, h - pad, fill=t["plot_grid"], dash=(2, 2))

        # Background dataset cloud
        r_dot = max(2, self._s(2))
        for (px_val, py_val), lbl in zip(pts, lbls):
            sx, sy = to_screen(float(px_val), float(py_val))
            dot_col = "#FDBA74" if lbl == 1 else "#93C5FD"
            if self.theme_name == "dark":
                dot_col = "#EA580C" if lbl == 1 else "#1D4ED8"
            c.create_oval(sx - r_dot, sy - r_dot, sx + r_dot, sy + r_dot, fill=dot_col, outline="")

        # Project current candidate
        x_std = (np.asarray(vals, dtype=float) - means) / stds
        cur_pc = x_std @ comps
        cx, cy = to_screen(float(cur_pc[0]), float(cur_pc[1]))

        # Draw connector lines to K-nearest neighbors in PCA space if available
        estimator = self.model
        if hasattr(self.model, "named_steps"):
            estimator = list(self.model.named_steps.values())[-1]

        if neighbor_indices is not None and hasattr(estimator, "_fit_X"):
            try:
                fit_X = np.asarray(estimator._fit_X, dtype=float)
                y_train = getattr(estimator, "_y", None)
                classes = list(getattr(estimator, "classes_", [0, 1]))
                for tr_idx in neighbor_indices:
                    nb_std = fit_X[int(tr_idx)]
                    nb_pc = nb_std @ comps
                    nx, ny = to_screen(float(nb_pc[0]), float(nb_pc[1]))
                    c.create_line(cx, cy, nx, ny, fill="#10B981", width=max(1, self._s(1)), dash=(3, 2))
                    nb_col = "#F97316"
                    if y_train is not None and int(classes[int(y_train[int(tr_idx)])]) == 0:
                        nb_col = "#3B82F6"
                    nr = self._s(3)
                    c.create_oval(nx - nr, ny - nr, nx + nr, ny + nr, fill=nb_col, outline="#10B981", width=1)
            except Exception:
                pass

        # Current candidate target crosshair
        ring_r = self._s(7)
        core_r = self._s(4)
        target_col = "#EA580C" if pred_class == 1 else "#2563EB"
        c.create_oval(cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r, outline=target_col, width=2)
        c.create_oval(cx - core_r, cy - core_r, cx + core_r, cy + core_r, fill=target_col, outline="#FFFFFF", width=1)

        # Color-coded legend in top-left corner
        lx = self._s(10)
        ly = self._s(11)
        lr = self._s(3)
        c.create_oval(lx - lr, ly - lr, lx + lr, ly + lr, fill="#F97316", outline="")
        c.create_text(lx + self._s(6), ly, text="Pulsar", fill=t["muted"], font=("Segoe UI", 7, "bold"), anchor="w")

        lx2 = lx + self._s(48)
        c.create_oval(lx2 - lr, ly - lr, lx2 + lr, ly + lr, fill="#3B82F6", outline="")
        c.create_text(lx2 + self._s(6), ly, text="Noise", fill=t["muted"], font=("Segoe UI", 7, "bold"), anchor="w")

        lx3 = lx2 + self._s(44)
        c.create_oval(lx3 - lr - 1, ly - lr - 1, lx3 + lr + 1, ly + lr + 1, outline=target_col, width=1)
        c.create_oval(lx3 - 1, ly - 1, lx3 + 1, ly + 1, fill=target_col, outline="")
        c.create_text(lx3 + self._s(7), ly, text="Candidate", fill=t["muted"], font=("Segoe UI", 7, "bold"), anchor="w")

    # =========================================================================
    # PAGE 2: MODEL PERFORMANCE & CONFUSION MATRIX DASHBOARD
    # =========================================================================
    def _build_performance_page(self, body: tk.Frame) -> None:
        # Top summary header row
        top_bar = self._reg_theme(tk.Frame(body), "bg", "bg")
        top_bar.pack(fill="x", pady=(0, self._s(10)))

        self.perf_heading_lbl = self._reg_theme(
            self._reg_theme(
                tk.Label(
                    top_bar,
                    text="Full-Dataset Model Evaluation & Diagnostic Metrics (HTRU_2.csv)",
                    font=("Segoe UI", 11, "bold"),
                    anchor="w",
                ),
                "bg",
                "bg",
            ),
            "fg",
            "heading",
        )
        self.perf_heading_lbl.pack(side="left")

        right_controls = self._reg_theme(tk.Frame(top_bar), "bg", "bg")
        right_controls.pack(side="right")

        self.eval_status_lbl = self._reg_theme(
            self._reg_theme(
                tk.Label(
                    right_controls,
                    text="",
                    font=("Segoe UI", 8, "bold"),
                    anchor="e",
                ),
                "bg",
                "bg",
            ),
            "fg",
            "muted",
        )
        self.eval_status_lbl.pack(side="left", padx=(0, self._s(10)))

        self.eval_csv_btn = self._reg_theme(
            self._reg_theme(
                tk.Button(
                    right_controls,
                    text="📂 Evaluate Custom CSV...",
                    font=("Segoe UI", 8, "bold"),
                    relief="flat",
                    bd=0,
                    padx=self._s(10),
                    pady=self._s(5),
                    cursor="hand2",
                    command=self._evaluate_custom_csv_dashboard,
                ),
                "bg",
                "btn_sec_bg",
            ),
            "fg",
            "btn_sec_fg",
        )
        self.eval_csv_btn.pack(side="left", padx=(0, self._s(6)))

        self.reeval_btn = tk.Button(
            right_controls,
            text="↻ Re-Evaluate Model",
            font=("Segoe UI", 8, "bold"),
            bg="#7C3AED",
            fg="#FFFFFF",
            activebackground="#6D28D9",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(12),
            pady=self._s(5),
            cursor="hand2",
            command=lambda: self._refresh_performance_dashboard(force=True),
        )
        self.reeval_btn.pack(side="left")

        # 4 KPI Cards Row
        kpi_row = self._reg_theme(tk.Frame(body), "bg", "bg")
        kpi_row.pack(fill="x", pady=(0, self._s(10)))
        for col_i in range(4):
            kpi_row.columnconfigure(col_i, weight=1)

        self.kpi_labels: dict[str, tk.Label] = {}
        kpi_specs = [
            ("acc", "Overall Accuracy", "#2563EB"),
            ("prec", "Pulsar Precision (Class 1)", "#EA580C"),
            ("rec", "Pulsar Recall (Sensitivity)", "#059669"),
            ("f1", "Pulsar F1-Score", "#7C3AED"),
        ]

        for idx, (k_key, k_title, accent) in enumerate(kpi_specs):
            outer = self._reg_theme(tk.Frame(kpi_row, padx=1, pady=1), "bg", "card_border")
            outer.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else self._s(6), 0))
            card = self._reg_theme(tk.Frame(outer, padx=self._s(12), pady=self._s(10)), "bg", "card_bg")
            card.pack(fill="both", expand=True)

            self._reg_theme(
                self._reg_theme(
                    tk.Label(card, text=k_title, font=("Segoe UI", 8, "bold"), anchor="w"),
                    "bg",
                    "card_bg",
                ),
                "fg",
                "muted",
            ).pack(fill="x")

            val_lbl = self._reg_theme(
                tk.Label(card, text="—", font=("Segoe UI", 16, "bold"), fg=accent, anchor="w"),
                "bg",
                "card_bg",
            )
            val_lbl.pack(fill="x", pady=(self._s(2), 0))
            self.kpi_labels[k_key] = val_lbl

        # Bottom Visual Split: 2x2 Confusion Matrix + Confidence Distribution Histogram
        viz_row = self._reg_theme(tk.Frame(body), "bg", "bg")
        viz_row.pack(fill="both", expand=True)
        viz_row.columnconfigure(0, weight=1)
        viz_row.columnconfigure(1, weight=1)

        cm_outer = self._reg_theme(tk.Frame(viz_row, padx=1, pady=1), "bg", "card_border")
        cm_outer.grid(row=0, column=0, sticky="nsew", padx=(0, self._s(7)))
        cm_card = self._reg_theme(tk.Frame(cm_outer, padx=self._s(12), pady=self._s(10)), "bg", "card_bg")
        cm_card.pack(fill="both", expand=True)

        self._reg_theme(
            self._reg_theme(
                tk.Label(cm_card, text="2×2 Confusion Matrix", font=("Segoe UI", 10, "bold"), anchor="w"),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).pack(fill="x", pady=(0, self._s(6)))

        self.cm_canvas = tk.Canvas(cm_card, width=self._s(440), height=self._s(290), highlightthickness=0, bd=0)
        self.cm_canvas.pack()

        hist_outer = self._reg_theme(tk.Frame(viz_row, padx=1, pady=1), "bg", "card_border")
        hist_outer.grid(row=0, column=1, sticky="nsew", padx=(self._s(7), 0))
        hist_card = self._reg_theme(tk.Frame(hist_outer, padx=self._s(12), pady=self._s(10)), "bg", "card_bg")
        hist_card.pack(fill="both", expand=True)

        self._reg_theme(
            self._reg_theme(
                tk.Label(
                    hist_card,
                    text="Predicted Pulsar Probability Distribution & Class Split",
                    font=("Segoe UI", 10, "bold"),
                    anchor="w",
                ),
                "bg",
                "card_bg",
            ),
            "fg",
            "heading",
        ).pack(fill="x", pady=(0, self._s(6)))

        self.dist_canvas = tk.Canvas(
            hist_card, width=self._s(440), height=self._s(290), highlightthickness=0, bd=0
        )
        self.dist_canvas.pack()

    def _evaluate_custom_csv_dashboard(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Labeled CSV File (8 Features + Target Class Column)",
            initialdir=str(self.base_dir),
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        in_path = Path(file_path)
        custom_rows: list[tuple[list[float], int]] = []
        try:
            with open(in_path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if not row or len(row) < 9:
                        continue
                    try:
                        feats = [float(v.strip()) for v in row[:8]]
                        lbl = int(float(row[8].strip()))
                        custom_rows.append((feats, lbl))
                    except ValueError:
                        if idx == 0:
                            continue
                        raise
        except Exception as exc:
            messagebox.showerror("CSV Read Error", f"Could not read labeled CSV:\n{exc}")
            return

        if not custom_rows:
            messagebox.showwarning(
                "Missing Ground-Truth Labels",
                "The selected CSV needs 8 feature columns plus a 9th binary target column (0 or 1).",
            )
            return

        self._refresh_performance_dashboard(force=True, custom_labeled=custom_rows, dataset_name=in_path.name)

    def _refresh_performance_dashboard(
        self,
        force: bool = False,
        custom_labeled: list[tuple[list[float], int]] | None = None,
        dataset_name: str = "HTRU_2.csv",
    ) -> None:
        if self._eval_cache is not None and not force and custom_labeled is None:
            self._draw_performance_visuals()
            return

        if custom_labeled is not None:
            labeled = custom_labeled
        else:
            rows = self._ensure_dataset_loaded()
            labeled = [(feats, lbl) for _, feats, lbl in rows if lbl is not None]
            dataset_name = "HTRU_2.csv"

        if not labeled:
            self.cm_canvas.delete("all")
            self.cm_canvas.create_text(
                self._s(220),
                self._s(145),
                text="HTRU_2.csv not found in project folder.",
                fill="#64748B",
                font=("Segoe UI", 10),
            )
            return

        # Visual feedback so user immediately sees re-evaluation running
        if hasattr(self, "reeval_btn"):
            self.reeval_btn.configure(text="⏳ Evaluating...", bg="#4C1D95")
            for lbl in self.kpi_labels.values():
                lbl.configure(text="...")
            self.root.update_idletasks()

        import time
        t0 = time.perf_counter()

        X_raw = np.array([item[0] for item in labeled], dtype=float)
        y_true = np.array([item[1] for item in labeled], dtype=int)
        X_in = self._prepare_matrix(X_raw)
        y_pred = np.asarray(self.model.predict(X_in), dtype=int)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_in)
            classes = list(getattr(self.model, "classes_", [0, 1]))
            p1_idx = classes.index(1) if 1 in classes else 0
            p1_scores = probs[:, p1_idx]
        else:
            p1_scores = np.where(y_pred == 1, 1.0, 0.0)

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        acc = (tp + tn) / max(1, len(y_true)) * 100.0
        prec = tp / max(1, tp + fp) * 100.0
        rec = tp / max(1, tp + fn) * 100.0
        f1 = (2 * prec * rec) / max(1e-6, prec + rec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        now_str = datetime.now().strftime("%H:%M:%S")

        self._eval_cache = {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "acc": acc,
            "prec": prec,
            "rec": rec,
            "f1": f1,
            "total": len(y_true),
            "n_pos": int(np.sum(y_true == 1)),
            "n_neg": int(np.sum(y_true == 0)),
            "p1_scores": p1_scores,
            "dataset_name": dataset_name,
            "elapsed_ms": elapsed_ms,
            "updated_at": now_str,
        }

        if hasattr(self, "perf_heading_lbl"):
            self.perf_heading_lbl.configure(
                text=f"Full-Dataset Model Evaluation & Diagnostic Metrics ({dataset_name})"
            )
        if hasattr(self, "eval_status_lbl"):
            self.eval_status_lbl.configure(
                text=f"✓ Evaluated {len(y_true):,} signals in {elapsed_ms:.0f} ms  •  {now_str}",
                fg="#059669",
            )
        if hasattr(self, "reeval_btn"):
            self.reeval_btn.configure(text="✓ Re-Evaluated!", bg="#059669")
            self.root.after(
                1100,
                lambda: self.reeval_btn.configure(text="↻ Re-Evaluate Model", bg="#7C3AED")
                if hasattr(self, "reeval_btn")
                else None,
            )

        self._draw_performance_visuals()

    def _draw_performance_visuals(self) -> None:
        if self._eval_cache is None:
            return
        d = self._eval_cache
        t = THEMES[self.theme_name]

        self.kpi_labels["acc"].configure(text=f"{d['acc']:.2f}%")
        self.kpi_labels["prec"].configure(text=f"{d['prec']:.2f}%")
        self.kpi_labels["rec"].configure(text=f"{d['rec']:.2f}%")
        self.kpi_labels["f1"].configure(text=f"{d['f1']:.2f}%")

        # Draw 2x2 Confusion Matrix
        c = self.cm_canvas
        c.delete("all")
        c.configure(bg=t["plot_bg"])
        w, h = int(c["width"]), int(c["height"])

        left_m = self._s(95)
        top_m = self._s(52)
        cell_w = (w - left_m - self._s(20)) // 2
        cell_h = (h - top_m - self._s(25)) // 2

        c.create_text(
            left_m + cell_w,
            self._s(16),
            text="PREDICTED CLASS",
            fill=t["heading"],
            font=("Segoe UI", 8, "bold"),
        )
        c.create_text(
            left_m + cell_w // 2,
            self._s(36),
            text="Noise (0)",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
        )
        c.create_text(
            left_m + cell_w + cell_w // 2,
            self._s(36),
            text="Pulsar (1)",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
        )

        c.create_text(
            self._s(44),
            top_m + cell_h // 2,
            text="Actual\nNoise (0)",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
            justify="center",
        )
        c.create_text(
            self._s(44),
            top_m + cell_h + cell_h // 2,
            text="Actual\nPulsar (1)",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
            justify="center",
        )

        cells = [
            (0, 0, "True Negative (TN)", d["tn"], d["n_neg"], "#DBEAFE" if self.theme_name == "light" else "#1E3A8A", "#1E3A8A" if self.theme_name == "light" else "#DBEAFE"),
            (0, 1, "False Positive (FP)", d["fp"], d["n_neg"], "#FEE2E2" if self.theme_name == "light" else "#7F1D1D", "#991B1B" if self.theme_name == "light" else "#FECACA"),
            (1, 0, "False Negative (FN)", d["fn"], d["n_pos"], "#FEF3C7" if self.theme_name == "light" else "#78350F", "#92400E" if self.theme_name == "light" else "#FDE68A"),
            (1, 1, "True Positive (TP)", d["tp"], d["n_pos"], "#FFEDD5" if self.theme_name == "light" else "#9A3412", "#9A3412" if self.theme_name == "light" else "#FFEDD5"),
        ]

        for r_i, c_i, title, count_val, row_tot, bg_c, fg_c in cells:
            x0 = left_m + c_i * cell_w + self._s(3)
            y0 = top_m + r_i * cell_h + self._s(3)
            x1 = x0 + cell_w - self._s(6)
            y1 = y0 + cell_h - self._s(6)
            c.create_rectangle(x0, y0, x1, y1, fill=bg_c, outline=t["card_border"], width=1)
            pct = count_val / max(1, row_tot) * 100.0
            c.create_text((x0 + x1) // 2, y0 + self._s(22), text=title, fill=fg_c, font=("Segoe UI", 8, "bold"))
            c.create_text((x0 + x1) // 2, (y0 + y1) // 2 + self._s(4), text=f"{count_val:,}", fill=fg_c, font=("Segoe UI", 15, "bold"))
            c.create_text((x0 + x1) // 2, y1 - self._s(18), text=f"({pct:.1f}% of class)", fill=fg_c, font=("Segoe UI", 8))

        # Draw Probability Histogram & Dataset Imbalance Breakdown
        dc = self.dist_canvas
        dc.delete("all")
        dc.configure(bg=t["plot_bg"])
        dw, dh = int(dc["width"]), int(dc["height"])

        # Class balance summary bar at top
        pad = self._s(18)
        bar_y0 = self._s(26)
        bar_y1 = self._s(48)
        usable_w = dw - 2 * pad
        neg_ratio = d["n_neg"] / max(1, d["total"])
        split_x = pad + neg_ratio * usable_w

        dc.create_text(
            pad,
            self._s(12),
            text=f"Dataset Class Balance ({d['total']:,} total signals):",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        dc.create_rectangle(pad, bar_y0, split_x, bar_y1, fill="#3B82F6", outline="")
        dc.create_rectangle(split_x, bar_y0, dw - pad, bar_y1, fill="#F97316", outline="")
        dc.create_text(
            pad + self._s(6),
            (bar_y0 + bar_y1) // 2,
            text=f"Noise: {d['n_neg']:,} ({neg_ratio * 100:.1f}%)",
            fill="#FFFFFF",
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        )
        dc.create_text(
            dw - pad - self._s(6),
            (bar_y0 + bar_y1) // 2,
            text=f"Pulsar: {d['n_pos']:,} ({(1 - neg_ratio) * 100:.1f}%)",
            fill="#FFFFFF",
            font=("Segoe UI", 7, "bold"),
            anchor="e",
        )

        # Histogram of predicted Pulsar probability (log-scaled height so both 0% and 100% peaks are clear)
        hist_y0 = self._s(106)
        hist_y1 = dh - self._s(30)
        dc.create_text(
            pad,
            self._s(62),
            text="Predicted Pulsar Probability Bins (Log Scale):",
            fill=t["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="nw",
        )
        dc.create_line(pad, hist_y1, dw - pad, hist_y1, fill=t["plot_grid"])

        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
        counts, _ = np.histogram(d["p1_scores"], bins=bins)
        log_vals = [math.log10(c_val + 1) for c_val in counts]
        max_log = max(1e-6, max(log_vals))

        n_bins = len(counts)
        slot_w = usable_w / n_bins
        bin_labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]

        for i, (cnt, l_val) in enumerate(zip(counts, log_vals)):
            bx0 = pad + i * slot_w + self._s(8)
            bx1 = pad + (i + 1) * slot_w - self._s(8)
            bar_h = (l_val / max_log) * (hist_y1 - hist_y0)
            by0 = hist_y1 - bar_h
            b_col = "#F97316" if i >= 3 else ("#94A3B8" if i == 2 else "#3B82F6")
            dc.create_rectangle(bx0, by0, bx1, hist_y1, fill=b_col, outline="")
            dc.create_text(
                (bx0 + bx1) // 2,
                by0 - self._s(3),
                text=f"{cnt:,}",
                fill=t["text"],
                font=("Segoe UI", 7, "bold"),
                anchor="s",
            )
            dc.create_text(
                (bx0 + bx1) // 2,
                hist_y1 + self._s(11),
                text=bin_labels[i],
                fill=t["muted"],
                font=("Segoe UI", 7),
            )

    # =========================================================================
    # PAGE 3: INTERACTIVE 3D-PROJECTED PULSAR OBSERVATORY & PHYSICS LAB
    # =========================================================================
    def _build_about_page(self, container: tk.Frame) -> None:
        cw = self._s(1010)
        ch = self._s(565)

        self.pulsar_canvas = tk.Canvas(
            container,
            width=cw,
            height=ch,
            bg="#030712",
            highlightthickness=0,
            bd=0,
        )
        self.pulsar_canvas.pack(fill="both", expand=True)

        rng = random.Random(42)
        # [x_norm, y_norm, radius, phase, parallax_speed, tint_type]
        self._bg_stars = [
            [
                rng.uniform(0.01, 0.99),
                rng.uniform(0.01, 0.99),
                rng.uniform(0.9, 2.6),
                rng.uniform(0.0, 2 * math.pi),
                rng.uniform(0.00015, 0.00065),
                rng.choice([0, 0, 1, 2]),
            ]
            for _ in range(145)
        ]
        self._shooting_stars = []
        self._wave_rings = []
        self._about_topic_idx = 0

        # Right-side Interactive Observatory Deck
        panel_x = self._s(535)
        panel_w = self._s(455)

        # 1. Interactive Physics Simulation Controls Card
        ctrl_card = tk.Frame(
            self.pulsar_canvas,
            bg="#091224",
            highlightbackground="#1E3A5F",
            highlightthickness=1,
            padx=self._s(12),
            pady=self._s(8),
        )

        hdr_row = tk.Frame(ctrl_card, bg="#091224")
        hdr_row.pack(fill="x", pady=(0, self._s(5)))

        tk.Label(
            hdr_row,
            text="⚡ INTERACTIVE PULSAR PHYSICS SIMULATOR",
            font=("Segoe UI", 8, "bold"),
            fg="#38BDF8",
            bg="#091224",
            anchor="w",
        ).pack(side="left")

        self.pause_anim_btn = tk.Button(
            hdr_row,
            text="⏸ Pause",
            font=("Segoe UI", 7, "bold"),
            bg="#1E293B",
            fg="#E2E8F0",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(8),
            pady=self._s(2),
            cursor="hand2",
            command=self._toggle_pulsar_pause,
        )
        self.pause_anim_btn.pack(side="right")

        sliders_grid = tk.Frame(ctrl_card, bg="#091224")
        sliders_grid.pack(fill="x")
        sliders_grid.columnconfigure(1, weight=1)

        # Slider 1: Spin Rate
        tk.Label(
            sliders_grid, text="Spin Rate:", font=("Segoe UI", 8, "bold"), fg="#CBD5E1", bg="#091224", width=11, anchor="w"
        ).grid(row=0, column=0, sticky="w")
        self.sim_speed_var = tk.DoubleVar(value=1.0)
        self.sim_speed_lbl = tk.Label(
            sliders_grid, text="1.0× (32 ms)", font=("Consolas", 8, "bold"), fg="#38BDF8", bg="#091224", width=12, anchor="e"
        )
        self.sim_speed_lbl.grid(row=0, column=2, sticky="e")
        tk.Scale(
            sliders_grid,
            from_=0.3,
            to=2.8,
            resolution=0.1,
            orient="horizontal",
            showvalue=False,
            variable=self.sim_speed_var,
            bg="#091224",
            troughcolor="#1E293B",
            highlightthickness=0,
            bd=0,
            sliderlength=self._s(12),
            width=self._s(6),
            cursor="sb_h_double_arrow",
            command=self._on_sim_controls_changed,
        ).grid(row=0, column=1, sticky="ew", padx=self._s(6))

        # Slider 2: Magnetic Tilt Angle
        tk.Label(
            sliders_grid, text="Mag. Tilt α:", font=("Segoe UI", 8, "bold"), fg="#CBD5E1", bg="#091224", width=11, anchor="w"
        ).grid(row=1, column=0, sticky="w", pady=(self._s(3), 0))
        self.sim_tilt_var = tk.DoubleVar(value=42.0)
        self.sim_tilt_lbl = tk.Label(
            sliders_grid, text="42° (Beacon)", font=("Consolas", 8, "bold"), fg="#F97316", bg="#091224", width=12, anchor="e"
        )
        self.sim_tilt_lbl.grid(row=1, column=2, sticky="e", pady=(self._s(3), 0))
        tk.Scale(
            sliders_grid,
            from_=0.0,
            to=75.0,
            resolution=1.0,
            orient="horizontal",
            showvalue=False,
            variable=self.sim_tilt_var,
            bg="#091224",
            troughcolor="#1E293B",
            highlightthickness=0,
            bd=0,
            sliderlength=self._s(12),
            width=self._s(6),
            cursor="sb_h_double_arrow",
            command=self._on_sim_controls_changed,
        ).grid(row=1, column=1, sticky="ew", padx=self._s(6), pady=(self._s(3), 0))

        # Slider 3: Interstellar Dispersion Measure (DM)
        tk.Label(
            sliders_grid, text="ISM Disp. DM:", font=("Segoe UI", 8, "bold"), fg="#CBD5E1", bg="#091224", width=11, anchor="w"
        ).grid(row=2, column=0, sticky="w", pady=(self._s(3), 0))
        self.sim_dm_var = tk.DoubleVar(value=75.0)
        self.sim_dm_lbl = tk.Label(
            sliders_grid, text="75 pc/cm³", font=("Consolas", 8, "bold"), fg="#A78BFA", bg="#091224", width=12, anchor="e"
        )
        self.sim_dm_lbl.grid(row=2, column=2, sticky="e", pady=(self._s(3), 0))
        tk.Scale(
            sliders_grid,
            from_=0.0,
            to=220.0,
            resolution=5.0,
            orient="horizontal",
            showvalue=False,
            variable=self.sim_dm_var,
            bg="#091224",
            troughcolor="#1E293B",
            highlightthickness=0,
            bd=0,
            sliderlength=self._s(12),
            width=self._s(6),
            cursor="sb_h_double_arrow",
            command=self._on_sim_controls_changed,
        ).grid(row=2, column=1, sticky="ew", padx=self._s(6), pady=(self._s(3), 0))

        # Quick Scenario Presets Row
        preset_row = tk.Frame(ctrl_card, bg="#091224")
        preset_row.pack(fill="x", pady=(self._s(6), 0))

        p_btn_cfg = {
            "font": ("Segoe UI", 7, "bold"),
            "relief": "flat",
            "bd": 0,
            "padx": self._s(8),
            "pady": self._s(3),
            "cursor": "hand2",
        }
        tk.Button(
            preset_row,
            text="✦ Classic Lighthouse",
            bg="#1E3A8A",
            fg="#DBEAFE",
            command=lambda: self._apply_sim_preset(1.0, 42.0, 75.0),
            **p_btn_cfg,
        ).pack(side="left", padx=(0, self._s(4)))

        tk.Button(
            preset_row,
            text="⚡ Millisecond Pulsar",
            bg="#7C2D12",
            fg="#FFEDD5",
            command=lambda: self._apply_sim_preset(2.5, 52.0, 140.0),
            **p_btn_cfg,
        ).pack(side="left", padx=(0, self._s(4)))

        tk.Button(
            preset_row,
            text="◌ Aligned (α=0°)",
            bg="#1E293B",
            fg="#94A3B8",
            command=lambda: self._apply_sim_preset(1.2, 0.0, 30.0),
            **p_btn_cfg,
        ).pack(side="left")

        self.pulsar_canvas.create_window(
            panel_x,
            self._s(14),
            anchor="nw",
            width=panel_w,
            window=ctrl_card,
        )

        # 2. Interactive 4-Chapter Science Explorer Card
        story_card = tk.Frame(
            self.pulsar_canvas,
            bg="#091224",
            highlightbackground="#38BDF8",
            highlightthickness=1,
            padx=self._s(13),
            pady=self._s(10),
        )

        tab_bar = tk.Frame(story_card, bg="#091224")
        tab_bar.pack(fill="x", pady=(0, self._s(8)))
        tab_bar.columnconfigure(0, weight=1, uniform="story_tabs")
        tab_bar.columnconfigure(1, weight=1, uniform="story_tabs")

        self._about_topics = [
            (
                "1. Cosmic Lighthouse",
                "#38BDF8",
                "Rotating Magnetized Neutron Star",
                "When a giant star collapses in a supernova, its core compresses into a city-sized "
                "sphere (~20 km wide) denser than an atomic nucleus.\n\n"
                "• Twin Radio Beams: Ultra-strong magnetic fields (10¹² Gauss) funnel synchrotron "
                "radiation out of both magnetic poles.\n"
                "• Why It Pulses: Because the magnetic axis is tilted at angle α relative to the spin "
                "axis, the beams sweep across space. Try setting Mag. Tilt α = 0° above—the beam misses "
                "Earth completely and the pulse vanishes!",
            ),
            (
                "2. HTRU2 & RFI Noise",
                "#F97316",
                "Finding Rare Needles in a Cosmic Haystack",
                "Radio telescopes record millions of periodic signals, but over 90% are man-made "
                "Radio Frequency Interference (RFI) from satellites, radar, and electronics.\n\n"
                "• Severe Class Imbalance: Out of 17,898 candidates in HTRU_2.csv, only 1,639 (9.2%) "
                "are genuine pulsar stars while 16,259 (90.8%) are noise.\n"
                "• High Precision & Recall: Your trained model filters out RFI in milliseconds without "
                "discarding rare astrophysical discoveries.",
            ),
            (
                "3. The 8 Curve Features",
                "#A78BFA",
                "Two Complementary Physical Signatures",
                "Each candidate is summarized by 4 statistical moments (Mean, Std. Dev., Excess Kurtosis, "
                "Skewness) across two curves:\n\n"
                "• Integrated Pulse Profile (Features 1–4): Folded brightness over one rotation. Real "
                "pulsars produce narrow, needle-sharp peaks (high Kurtosis_IP).\n"
                "• DM-SNR Curve (Features 5–8): Interstellar electrons slow down lower radio frequencies "
                "(watch the Cyan vs. Orange waves travel from the pulsar to the dish!). True pulsars "
                "peak at a non-zero Dispersion Measure.",
            ),
            (
                "4. How KNN + Scaler Decide",
                "#34D399",
                f"Inside {self.model_label}",
                "Raw features span vastly different scales—Kurtosis_IP sits around [-1.8, 8.0], whereas "
                "Skewness_DMSNR reaches up to 1,191!\n\n"
                "• Step 1 — StandardScaler: Converts every feature into a standardized Z-score "
                "(z = (x − μ) / σ) so all 8 dimensions contribute fairly.\n"
                "• Step 2 — K-Nearest Neighbors: Computes 8D Euclidean distance to the closest labeled "
                "signals in HTRU2 and votes on Pulsar (1) vs. Noise (0).",
            ),
        ]

        self._topic_btns: list[tk.Button] = []
        for idx, (short_lbl, accent_col, _, _) in enumerate(self._about_topics):
            row, col = divmod(idx, 2)
            btn = tk.Button(
                tab_bar,
                text=short_lbl,
                font=("Segoe UI", 7, "bold"),
                relief="flat",
                bd=0,
                padx=self._s(6),
                pady=self._s(4),
                cursor="hand2",
                command=lambda i=idx: self._select_about_topic(i),
            )
            btn.grid(
                row=row,
                column=col,
                sticky="ew",
                padx=(0, self._s(4)) if col == 0 else (0, 0),
                pady=(0, self._s(4)) if row == 0 else (0, 0),
            )
            self._topic_btns.append(btn)

        self.story_card_widget = story_card
        self.story_title_lbl = tk.Label(
            story_card,
            text="",
            font=("Segoe UI", 10, "bold"),
            fg="#38BDF8",
            bg="#091224",
            anchor="w",
        )
        self.story_title_lbl.pack(fill="x", pady=(0, self._s(5)))

        self.story_body_lbl = tk.Label(
            story_card,
            text="",
            font=("Segoe UI", 8),
            fg="#E2E8F0",
            bg="#091224",
            justify="left",
            wraplength=panel_w - self._s(30),
            anchor="nw",
        )
        self.story_body_lbl.pack(fill="both", expand=True)

        self.pulsar_canvas.create_window(
            panel_x,
            self._s(164),
            anchor="nw",
            width=panel_w,
            height=self._s(344),
            window=story_card,
        )

        self._select_about_topic(0)

        back_btn = tk.Button(
            self.pulsar_canvas,
            text="← Back to Live Signal Classifier",
            font=("Segoe UI", 9, "bold"),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=self._s(14),
            pady=self._s(6),
            cursor="hand2",
            command=lambda: self.switch_page("classifier"),
        )
        self.pulsar_canvas.create_window(
            panel_x + panel_w,
            ch - self._s(12),
            anchor="se",
            window=back_btn,
        )

    def _select_about_topic(self, idx: int) -> None:
        self._about_topic_idx = idx
        _, accent, title, body = self._about_topics[idx]
        self.story_card_widget.configure(highlightbackground=accent)
        self.story_title_lbl.configure(text=title, fg=accent)
        self.story_body_lbl.configure(text=body)
        for i, btn in enumerate(self._topic_btns):
            t_accent = self._about_topics[i][1]
            if i == idx:
                btn.configure(bg=t_accent, fg="#030712")
            else:
                btn.configure(bg="#13223F", fg="#94A3B8")

    def _on_sim_controls_changed(self, _val=None) -> None:
        self._sim_speed = float(self.sim_speed_var.get())
        self._sim_tilt_deg = float(self.sim_tilt_var.get())
        self._sim_dm = float(self.sim_dm_var.get())

        period_ms = 32.0 / max(0.2, self._sim_speed)
        self.sim_speed_lbl.configure(text=f"{self._sim_speed:.1f}× ({period_ms:.0f} ms)")
        tilt_tag = "No Sweep" if self._sim_tilt_deg < 8 else ("Beacon" if self._sim_tilt_deg < 55 else "Wide Sweep")
        self.sim_tilt_lbl.configure(text=f"{int(self._sim_tilt_deg)}° ({tilt_tag})")
        self.sim_dm_lbl.configure(text=f"{int(self._sim_dm)} pc/cm³")

    def _apply_sim_preset(self, speed: float, tilt: float, dm: float) -> None:
        self.sim_speed_var.set(speed)
        self.sim_tilt_var.set(tilt)
        self.sim_dm_var.set(dm)
        self._on_sim_controls_changed()
        if self._anim_paused:
            self._toggle_pulsar_pause()

    def _toggle_pulsar_pause(self) -> None:
        self._anim_paused = not self._anim_paused
        if self._anim_paused:
            self.pause_anim_btn.configure(text="▶ Resume", bg="#059669", fg="#FFFFFF")
        else:
            self.pause_anim_btn.configure(text="⏸ Pause", bg="#1E293B", fg="#E2E8F0")

    def _start_pulsar_animation(self) -> None:
        if self._anim_running:
            return
        self._anim_running = True
        self._animate_pulsar_frame()

    def _stop_pulsar_animation(self) -> None:
        self._anim_running = False
        if self._anim_after_id is not None:
            try:
                self.root.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

    def _project_3d_point(
        self,
        x: float,
        y: float,
        z: float,
        cx: float,
        cy: float,
        fov: float = 520.0,
    ) -> tuple[float, float, float]:
        """Project 3D coordinates (x, y, z) onto 2D canvas with perspective scaling."""
        # Slight camera elevation pitch so equator rings and poles look 3D
        cam_pitch = 0.28
        cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
        y2 = y * cp - z * sp
        z2 = y * sp + z * cp
        depth_scale = fov / max(120.0, fov + z2)
        return cx + x * depth_scale, cy + y2 * depth_scale, z2

    def _animate_pulsar_frame(self) -> None:
        if not self._anim_running or self.active_page != "about":
            return

        c = self.pulsar_canvas
        c.delete("anim")

        cw = int(c.winfo_width()) or self._s(1010)
        ch = int(c.winfo_height()) or self._s(565)

        cx = self._s(265)
        cy = self._s(182)

        # 1. Cosmic Nebula Backdrop + Parallax Twinkling Starfield
        for r_neb, col_neb in (
            (self._s(175), "#071126"),
            (self._s(125), "#0B1B3A"),
            (self._s(78), "#102854"),
        ):
            c.create_oval(
                cx - r_neb, cy - r_neb * 0.82, cx + r_neb, cy + r_neb * 0.82,
                fill=col_neb, outline="", tags="anim",
            )

        for star in self._bg_stars:
            if not self._anim_paused:
                star[0] = (star[0] - star[4] * (0.4 + 0.6 * self._sim_speed)) % 1.0
            sx = star[0] * cw
            sy = star[1] * ch
            twinkle = 0.45 + 0.55 * math.sin(self._pulsar_angle * 2.0 + star[3])
            base_v = int(95 + 150 * twinkle)
            if star[5] == 1:
                color = f"#{int(base_v * 0.7):02x}{int(base_v * 0.88):02x}{min(255, base_v + 25):02x}"
            elif star[5] == 2:
                color = f"#{min(255, base_v + 20):02x}{int(base_v * 0.85):02x}{int(base_v * 0.65):02x}"
            else:
                color = f"#{base_v:02x}{base_v:02x}{min(255, base_v + 18):02x}"
            r = star[2] * self.ui_scale * 0.68
            c.create_oval(sx - r, sy - r, sx + r, sy + r, fill=color, outline="", tags="anim")

        # Occasional Shooting Star
        if not self._anim_paused and random.random() < 0.035 and len(self._shooting_stars) < 2:
            self._shooting_stars.append([random.uniform(self._s(80), self._s(480)), self._s(15), random.uniform(14, 22)])

        alive_meteors = []
        for m in self._shooting_stars:
            mx, my, mlen = m
            c.create_line(mx, my, mx - mlen * 1.8, my + mlen, fill="#7DD3FC", width=max(1, self._s(1)), tags="anim")
            c.create_oval(mx - mlen * 1.8 - 2, my + mlen - 2, mx - mlen * 1.8 + 2, my + mlen + 2, fill="#FFFFFF", outline="", tags="anim")
            if not self._anim_paused:
                m[0] -= self._s(14)
                m[1] += self._s(8)
            if m[0] > 0 and m[1] < ch:
                alive_meteors.append(m)
        self._shooting_stars = alive_meteors

        # 2. 3D Kinematics of Neutron Star & Tilted Magnetic Dipole
        alpha = math.radians(self._sim_tilt_deg)
        omega = self._pulsar_angle
        # Unit vector of North Magnetic Pole in 3D (x: right, y: down, z: toward viewer)
        # At omega = 0, North pole tilts toward viewer (+z) and upward (-y)
        mx_u = math.sin(alpha) * math.sin(omega)
        my_u = -math.cos(alpha)
        mz_u = math.sin(alpha) * math.cos(omega)

        # Rotation Axis (Vertical Spin Pole)
        axis_len = self._s(132)
        ax_top_x, ax_top_y, _ = self._project_3d_point(0, -axis_len, 0, cx, cy)
        ax_bot_x, ax_bot_y, _ = self._project_3d_point(0, axis_len, 0, cx, cy)
        c.create_line(
            ax_top_x, ax_top_y, ax_bot_x, ax_bot_y,
            fill="#475569", dash=(4, 4), width=max(1, self._s(1)), tags="anim",
        )
        c.create_text(
            ax_top_x, ax_top_y - self._s(10),
            text="SPIN AXIS (Ω)", fill="#94A3B8", font=("Segoe UI", 7, "bold"), tags="anim",
        )

        # Helper to rotate point from magnetic pole frame to world 3D frame
        # Magnetic pole frame has pole along (0, -1, 0); we tilt by alpha around X, then spin by omega around Y
        ca, sa = math.cos(alpha), math.sin(alpha)
        cw_o, sw_o = math.cos(omega), math.sin(omega)

        def mag_to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            # Tilt around X axis so (0, -1, 0) -> (0, -cos(a), sin(a))
            y1 = ly * ca - lz * sa
            z1 = ly * sa + lz * ca
            x1 = lx
            # Rotate around Y spin axis by omega
            x2 = x1 * cw_o + z1 * sw_o
            z2 = -x1 * sw_o + z1 * cw_o
            return x2, y1, z2

        # 3. Back Half of 3D Equatorial Plasma Disk
        eq_r = self._s(54)
        back_disk_pts = []
        front_disk_pts = []
        for i in range(49):
            ang_d = (i / 48.0) * 2 * math.pi
            dx = eq_r * math.cos(ang_d)
            dz = eq_r * math.sin(ang_d)
            px, py, pz = self._project_3d_point(dx, 0.0, dz, cx, cy)
            if pz >= 0:
                back_disk_pts.extend([px, py])
            else:
                front_disk_pts.extend([px, py])
        if len(back_disk_pts) >= 4:
            c.create_line(back_disk_pts, fill="#1E3A8A", width=max(1, self._s(2)), smooth=True, tags="anim")

        # 4. 3D Curved Magnetic Dipole Loops + Streaming Relativistic Particles
        loop_col = "#2563EB" if self._about_topic_idx != 0 else "#38BDF8"
        for azimuth_deg in (0, 60, 120, 180, 240, 300):
            az = math.radians(azimuth_deg)
            c_az, s_az = math.cos(az), math.sin(az)
            for shell_r in (self._s(64), self._s(96)):
                pts_loop = []
                for step in range(25):
                    theta = (step / 24.0) * math.pi
                    r_val = shell_r * (math.sin(theta) ** 2)
                    lx = r_val * math.sin(theta) * c_az
                    ly = -r_val * math.cos(theta)
                    lz = r_val * math.sin(theta) * s_az
                    wx, wy, wz = mag_to_world(lx, ly, lz)
                    sx, sy, _ = self._project_3d_point(wx, wy, wz, cx, cy)
                    pts_loop.extend([sx, sy])
                c.create_line(pts_loop, fill=loop_col, width=max(1, self._s(1)), smooth=True, tags="anim")

            # Animated plasma particle streaming along outer dipole loop
            p_theta = ((self._pulsar_angle * 0.75 + az) % math.pi)
            pr_val = self._s(96) * (math.sin(p_theta) ** 2)
            plx = pr_val * math.sin(p_theta) * c_az
            ply = -pr_val * math.cos(p_theta)
            plz = pr_val * math.sin(p_theta) * s_az
            pwx, pwy, pwz = mag_to_world(plx, ply, plz)
            psx, psy, _ = self._project_3d_point(pwx, pwy, pwz, cx, cy)
            pr_dot = self._s(2)
            c.create_oval(
                psx - pr_dot, psy - pr_dot, psx + pr_dot, psy + pr_dot,
                fill="#7DD3FC", outline="", tags="anim",
            )

        # 5. Twin Volumetric Radio Lighthouse Beams (3D Projected Cones)
        beam_len = self._s(182)
        for pole_sign in (1.0, -1.0):
            # Tip of beam in magnetic frame is (0, -pole_sign * beam_len, 0)
            wx_tip, wy_tip, wz_tip = mag_to_world(0.0, -pole_sign * beam_len, 0.0)
            tip_x, tip_y, tip_z = self._project_3d_point(wx_tip, wy_tip, wz_tip, cx, cy)

            # Base of beam on neutron star surface
            wx_base, wy_base, wz_base = mag_to_world(0.0, -pole_sign * self._s(14), 0.0)
            base_x, base_y, _ = self._project_3d_point(wx_base, wy_base, wz_base, cx, cy)

            dx_b = tip_x - base_x
            dy_b = tip_y - base_y
            dist_b = max(1.0, math.hypot(dx_b, dy_b))
            perp_x = -dy_b / dist_b
            perp_y = dx_b / dist_b

            # Foreshortening perspective factor makes beam flare wider when pointing at viewer!
            facing_factor = 1.0 + max(0.0, -tip_z / 260.0) * 0.85

            for half_w, fill_cone in (
                (self._s(44) * facing_factor, "#0A2547"),
                (self._s(24) * facing_factor, "#0369A1"),
                (self._s(10) * facing_factor, "#7DD3FC"),
            ):
                p1x = tip_x + perp_x * half_w
                p1y = tip_y + perp_y * half_w
                p2x = tip_x - perp_x * half_w
                p2y = tip_y - perp_y * half_w
                c.create_polygon(
                    base_x, base_y, p1x, p1y, p2x, p2y,
                    fill=fill_cone, outline="", tags="anim",
                )

            # Glowing polar cap hotspot
            if tip_z < 45:
                cap_r = self._s(5)
                c.create_oval(
                    base_x - cap_r, base_y - cap_r, base_x + cap_r, base_y + cap_r,
                    fill="#FFFFFF", outline="#38BDF8", width=1, tags="anim",
                )

        # 6. Central Ultra-Dense Neutron Star Sphere + Front Equator Ring
        # Calculate alignment with Earth Radio Telescope located at bottom-left (telescope_x, telescope_y)
        dish_x = self._s(92)
        dish_y = self._s(358)
        los_dx = dish_x - cx
        los_dy = dish_y - cy
        los_norm = max(1.0, math.hypot(los_dx, los_dy))
        los_ux, los_uy = los_dx / los_norm, los_dy / los_norm

        # Check alignment of either North or South 2D-projected beam with Earth line of sight
        n_tip_x, n_tip_y, n_tip_z = self._project_3d_point(*mag_to_world(0.0, -beam_len, 0.0), cx, cy)
        s_tip_x, s_tip_y, s_tip_z = self._project_3d_point(*mag_to_world(0.0, beam_len, 0.0), cx, cy)

        align_n = max(0.0, ((n_tip_x - cx) * los_ux + (n_tip_y - cy) * los_uy) / max(1.0, math.hypot(n_tip_x - cx, n_tip_y - cy)))
        align_s = max(0.0, ((s_tip_x - cx) * los_ux + (s_tip_y - cy) * los_uy) / max(1.0, math.hypot(s_tip_x - cx, s_tip_y - cy)))
        # Only triggers when magnetic tilt is wide enough to sweep across Earth's line of sight
        tilt_reach = min(1.0, self._sim_tilt_deg / 22.0)
        raw_align = max(align_n if n_tip_z < 60 else 0.0, align_s if s_tip_z < 60 else 0.0) * tilt_reach
        pulse_intensity = (raw_align ** 14)

        halo_r = self._s(25) + pulse_intensity * self._s(8)
        mid_r = self._s(16) + pulse_intensity * self._s(3)
        core_r = self._s(11)

        c.create_oval(
            cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r,
            fill="#0F294A", outline="#2563EB", width=1, tags="anim",
        )
        c.create_oval(
            cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
            fill="#0284C7", outline="", tags="anim",
        )
        c.create_oval(
            cx - core_r, cy - core_r, cx + core_r, cy + core_r,
            fill="#F8FAFC", outline="#BAE6FD", width=max(1, self._s(2)), tags="anim",
        )

        if len(front_disk_pts) >= 4:
            c.create_line(front_disk_pts, fill="#38BDF8", width=max(1, self._s(2)), smooth=True, tags="anim")

        # 7. Interstellar Medium (ISM) Cloud + Radio Wavefront Packets + Earth Radio Telescope Dish
        mid_los_x = (cx + dish_x) * 0.52
        mid_los_y = (cy + dish_y) * 0.52
        ism_rx = self._s(58)
        ism_ry = self._s(18)
        ism_outline = "#A78BFA" if self._about_topic_idx == 2 else "#312E81"
        c.create_oval(
            mid_los_x - ism_rx, mid_los_y - ism_ry, mid_los_x + ism_rx, mid_los_y + ism_ry,
            fill="#13112E", outline=ism_outline, dash=(3, 2), width=1, tags="anim",
        )
        c.create_text(
            mid_los_x + self._s(66), mid_los_y,
            text=f"Interstellar Plasma\n(DM = {int(self._sim_dm)} pc/cm³)",
            fill="#A78BFA", font=("Segoe UI", 7, "bold"), anchor="w", tags="anim",
        )

        # Spawn traveling radio pulse packets whenever beam hits Earth line-of-sight
        if not self._anim_paused and pulse_intensity > 0.68:
            if not self._wave_rings or self._wave_rings[-1][0] > 0.22:
                self._wave_rings.append([0.04])

        alive_packets = []
        dm_lag = (self._sim_dm / 220.0) * 0.16  # Low-frequency radio wave lags behind high-frequency wave!
        for pkt in self._wave_rings:
            prog = pkt[0]
            # High-frequency radio wave (Orange - arrives first)
            if prog <= 1.0:
                wx = cx + (dish_x - cx) * prog
                wy = cy + (dish_y - cy) * prog
                r_arc = self._s(10) + prog * self._s(14)
                c.create_arc(
                    wx - r_arc, wy - r_arc, wx + r_arc, wy + r_arc,
                    start=195, extent=65, style="arc", outline="#F97316", width=max(2, self._s(2)), tags="anim",
                )
            # Low-frequency dispersed wave (Cyan - delayed by DM)
            prog_low = prog - dm_lag
            if 0.0 <= prog_low <= 1.0 and self._sim_dm > 5:
                wx2 = cx + (dish_x - cx) * prog_low
                wy2 = cy + (dish_y - cy) * prog_low
                r_arc2 = self._s(10) + prog_low * self._s(14)
                c.create_arc(
                    wx2 - r_arc2, wy2 - r_arc2, wx2 + r_arc2, wy2 + r_arc2,
                    start=195, extent=65, style="arc", outline="#38BDF8", width=max(2, self._s(2)), tags="anim",
                )
            if not self._anim_paused:
                pkt[0] += 0.045 * (0.65 + 0.35 * self._sim_speed)
            if pkt[0] <= 1.0 + dm_lag:
                alive_packets.append(pkt)
        self._wave_rings = alive_packets

        # Draw Parabolic Radio Telescope Dish on Earth (bottom-left)
        dish_hit = any(abs(p[0] - 0.96) < 0.08 for p in self._wave_rings) or pulse_intensity > 0.55
        dish_glow = "#F97316" if dish_hit else "#38BDF8"
        # Pedestal base
        c.create_polygon(
            dish_x - self._s(14), dish_y + self._s(26),
            dish_x + self._s(14), dish_y + self._s(26),
            dish_x + self._s(6), dish_y + self._s(8),
            dish_x - self._s(6), dish_y + self._s(8),
            fill="#1E293B", outline="#475569", width=1, tags="anim",
        )
        # Parabolic reflector arc tilted toward pulsar
        c.create_arc(
            dish_x - self._s(24), dish_y - self._s(18),
            dish_x + self._s(24), dish_y + self._s(20),
            start=210, extent=150, style="arc", outline="#E2E8F0", width=max(2, self._s(3)), tags="anim",
        )
        # Feed horn antenna
        c.create_line(dish_x, dish_y + self._s(4), dish_x + self._s(11), dish_y - self._s(11), fill="#94A3B8", width=2, tags="anim")
        c.create_oval(
            dish_x + self._s(8), dish_y - self._s(14),
            dish_x + self._s(14), dish_y - self._s(8),
            fill=dish_glow, outline="#FFFFFF", width=1, tags="anim",
        )
        if dish_hit:
            c.create_oval(
                dish_x + self._s(3), dish_y - self._s(19),
                dish_x + self._s(19), dish_y - self._s(3),
                outline="#F97316", width=1, tags="anim",
            )
        c.create_text(
            dish_x, dish_y + self._s(35),
            text="PARKES RADIO TELESCOPE", fill="#94A3B8", font=("Segoe UI", 6, "bold"), tags="anim",
        )

        # 8. Top-Left Live Physics Telemetry HUD
        freq_hz = 31.2 * self._sim_speed
        hud_x = self._s(18)
        hud_y = self._s(14)
        c.create_text(
            hud_x, hud_y,
            text=f"SPIN: {freq_hz:.1f} Hz   •   B-FIELD: 1.4×10¹² G",
            fill="#7DD3FC", font=("Consolas", 8, "bold"), anchor="nw", tags="anim",
        )
        status_txt = "⚡ BEAM DETECTED AT EARTH" if dish_hit else "◌ SWEEPING DEEP SPACE"
        status_col = "#F97316" if dish_hit else "#64748B"
        c.create_text(
            hud_x, hud_y + self._s(16),
            text=status_txt,
            fill=status_col, font=("Consolas", 8, "bold"), anchor="nw", tags="anim",
        )

        # 9. Bottom-Left Dual-Trace Live Oscilloscope (Folded Pulse + DM Dispersed Arrival)
        if not self._anim_paused:
            self._pulse_history.pop(0)
            noise_jitter = random.uniform(-0.03, 0.03)
            self._pulse_history.append(max(0.0, min(1.05, pulse_intensity + noise_jitter)))

            # Delayed dispersed wave trace
            delay_frames = int((self._sim_dm / 220.0) * 14)
            delayed_src = self._pulse_history[-1 - min(len(self._pulse_history) - 1, delay_frames)]
            self._dm_history.pop(0)
            self._dm_history.append(max(0.0, min(1.05, delayed_src * 0.85 + random.uniform(-0.025, 0.025))))

        box_x0 = self._s(18)
        box_y0 = self._s(414)
        box_x1 = self._s(515)
        box_y1 = ch - self._s(12)

        c.create_rectangle(
            box_x0, box_y0, box_x1, box_y1,
            fill="#070E1D", outline="#1E3A5F", width=1, tags="anim",
        )
        c.create_text(
            box_x0 + self._s(10),
            box_y0 + self._s(10),
            text="LIVE TELESCOPE RECEIVER   —   ■ High-Freq Pulse (Features 1–4)   ■ DM-Delayed Wave (Features 5–8)",
            fill="#93C5FD",
            font=("Segoe UI", 7, "bold"),
            anchor="w",
            tags="anim",
        )

        base_y = box_y1 - self._s(14)
        amp_h = (box_y1 - box_y0) - self._s(36)
        c.create_line(
            box_x0 + self._s(10), base_y, box_x1 - self._s(10), base_y,
            fill="#1E293B", tags="anim",
        )

        n_pts = len(self._pulse_history)
        usable_w = (box_x1 - box_x0) - self._s(20)
        trace_main = []
        trace_dm = []
        for i in range(n_pts):
            px = box_x0 + self._s(10) + (i / (n_pts - 1)) * usable_w
            py1 = base_y - self._pulse_history[i] * amp_h
            py2 = base_y - self._dm_history[i] * amp_h
            trace_main.extend([px, py1])
            trace_dm.extend([px, py2])

        if self._sim_dm > 5:
            c.create_line(
                trace_dm,
                fill="#38BDF8",
                width=max(1, self._s(2)),
                smooth=True,
                tags="anim",
            )
        c.create_line(
            trace_main,
            fill="#F97316",
            width=max(2, self._s(2)),
            smooth=True,
            tags="anim",
        )

        if not self._anim_paused:
            self._pulsar_angle = (self._pulsar_angle + 0.085 * self._sim_speed) % (2 * math.pi)
        self._anim_after_id = self.root.after(30, self._animate_pulsar_frame)

    # =========================================================================
    # SHARED LOGIC, SLIDERS, PREDICTION, EXPLAINABILITY, SNAPSHOT & BATCH CSV
    # =========================================================================
    def _bind_shortcuts(self) -> None:
        self.root.bind("<Return>", lambda _e: self.predict() if self.active_page == "classifier" else None)
        self.root.bind(
            "<Control-r>",
            lambda _e: self.load_random_sample(None) if self.active_page == "classifier" else None,
        )
        self.root.bind(
            "<Control-R>",
            lambda _e: self.load_random_sample(None) if self.active_page == "classifier" else None,
        )
        self.root.bind(
            "<Escape>",
            lambda _e: self.clear_fields() if self.active_page == "classifier" else self.switch_page("classifier"),
        )

    def _on_model_switched(self, _event=None) -> None:
        chosen_name = self.model_var.get()
        chosen_path = self.base_dir / chosen_name
        if chosen_path.exists():
            self._load_model_artifact(chosen_path)
            self.subtitle_label.configure(
                text=f"Loaded Model: {self.model_label}   |   8 Continuous Signal Features"
            )
            self.predict()

    def _mark_slider_touched(self, key: str) -> None:
        """Called by mouse/keyboard bindings on a slider: the next slider callback is a real user move."""
        self._slider_touch_until[key] = time.monotonic() + 0.35

    def _on_slider_moved(self, key: str, val_str: str) -> None:
        if self._syncing_slider:
            return
        # Tk fires a Scale's command asynchronously (at idle) even when the value was changed from code
        # (slider.set() in _update_single_field_visuals). By then _syncing_slider is already False, so
        # those programmatic callbacks used to look like user moves and overwrote the real sample source
        # ("Preset Pulsar Sample", "HTRU_2.csv Row #...", ...) with "What-If Slider". Only react when the
        # user actually touched this slider a moment ago.
        if time.monotonic() > self._slider_touch_until.get(key, 0.0):
            return
        try:
            val = float(self.sliders[key].get())
        except (tk.TclError, ValueError, KeyError):
            val = float(val_str)
        self._slider_target_vals[key] = val
        self._syncing_slider = True
        try:
            entry = self.entries[key]
            entry.delete(0, tk.END)
            entry.insert(0, f"{val:.4f}")
            self.current_actual_label = None
            self.current_source_note = "What-If Slider"
            self._update_single_field_visuals(key)
            self.predict(play_sound=False, log_history=False)
        finally:
            self._syncing_slider = False

    def _on_field_edited(self, key: str) -> None:
        # <KeyRelease> also fires for Enter, Ctrl (Ctrl+R), Tab, Shift, arrows... Those don't edit the value,
        # so they must not wipe the sample's source / ground truth.
        if self.entries[key].get() == self._entry_text_cache.get(key, ""):
            return
        self.current_actual_label = None
        self.current_source_note = "Manual Input"
        self._update_single_field_visuals(key)
        self._schedule_auto_predict()

    def _schedule_auto_predict(self) -> None:
        if self._type_predict_after_id is not None:
            try:
                self.root.after_cancel(self._type_predict_after_id)
            except Exception:
                pass
            self._type_predict_after_id = None

        def _run_if_valid() -> None:
            self._type_predict_after_id = None
            if self.active_page != "classifier":
                return
            for k, _, _, _ in ALL_FEATURES:
                txt = self.entries[k].get().strip()
                if not txt or txt in ("-", "+", ".", "-.", "+."):
                    return
                try:
                    float(txt)
                except ValueError:
                    return
            self.predict(play_sound=False, log_history=False)

        self._type_predict_after_id = self.root.after(220, _run_if_valid)

    def _update_single_field_visuals(self, key: str) -> None:
        idx = next(i for i, item in enumerate(ALL_FEATURES) if item[0] == key)
        _, _, _, (lo, hi) = ALL_FEATURES[idx]
        entry = self.entries[key]
        badge = self.z_badges[key]
        slider = self.sliders.get(key)
        raw = entry.get().strip()
        self._entry_text_cache[key] = entry.get()
        t = THEMES[self.theme_name]

        if not raw:
            entry.configure(bg=t["entry_bg"])
            badge.configure(text="—", fg=t["muted"], bg=t["plot_bg"])
            return

        try:
            val = float(raw)
        except ValueError:
            entry.configure(bg="#FEE2E2" if self.theme_name == "light" else "#7F1D1D")
            badge.configure(text="ERR", fg="#B91C1C", bg="#FEE2E2")
            return

        if slider is not None and not self._syncing_slider:
            self._syncing_slider = True
            try:
                clamped = float(slider.cget("to")) if val > hi else (float(slider.cget("from")) if val < lo else val)
                res = float(slider.cget("resolution"))
                if res > 0:
                    snapped = round(round((clamped - lo) / res) * res + lo, 4)
                else:
                    snapped = clamped
                self._slider_target_vals[key] = snapped
                slider.set(clamped)
            finally:
                self._syncing_slider = False

        if val < lo or val > hi:
            entry.configure(bg="#FEF3C7" if self.theme_name == "light" else "#78350F")
        else:
            entry.configure(bg=t["entry_bg"])

        stats = self._get_means_stds()
        if stats is not None:
            means, stds = stats
            z = (val - means[idx]) / stds[idx]
            sign = "+" if z >= 0 else ""
            if abs(z) >= 2.0:
                badge.configure(text=f"{sign}{z:.1f}σ", fg="#9A3412", bg="#FFEDD5")
            elif abs(z) >= 1.0:
                badge.configure(text=f"{sign}{z:.1f}σ", fg="#1D4ED8", bg="#DBEAFE")
            else:
                badge.configure(text=f"{sign}{z:.1f}σ", fg=t["subtext"], bg=t["plot_bg"])
        else:
            badge.configure(text="OK", fg="#15803D", bg="#DCFCE7")

    def _refresh_all_field_visuals(self) -> None:
        for key, _, _, _ in ALL_FEATURES:
            self._update_single_field_visuals(key)

    def load_sample(
        self,
        values: list[float],
        actual_label: int | None = None,
        source_note: str | None = None,
    ) -> None:
        for (key, _, _, _), val in zip(ALL_FEATURES, values):
            entry = self.entries[key]
            entry.delete(0, tk.END)
            entry.insert(0, f"{val:.4f}")

        self._refresh_all_field_visuals()
        self.current_actual_label = actual_label
        self.current_source_note = source_note
        self.last_prediction_summary = None

        t = THEMES[self.theme_name]
        self.result_border.configure(bg=t["card_border"])
        for widget in (
            self.result_box,
            self.result_title.master,
            self.result_title,
            self.result_badge,
            self.conf_row,
            self.result_conf,
            self.result_explain,
            self.result_truth,
        ):
            widget.configure(bg=t["card_bg"])

        src_label = f" ({source_note})" if source_note else ""
        self.result_title.configure(
            text=f"Values loaded{src_label} — Click 'Log & Ping' to classify",
            fg=t["text"],
        )
        self.result_badge.configure(text="READY", fg=t["heading"], bg=t["plot_bg"])
        self.result_conf.configure(
            text="Values are filled in. Click 'Log & Ping' whenever you want to run and log the prediction.",
            fg=t["subtext"],
        )
        if hasattr(self, "prob_bar_canvas"):
            self.prob_bar_canvas.delete("all")
            self.prob_bar_canvas.configure(bg=t["card_bg"])
        self.result_explain.configure(text="")
        self.result_truth.configure(text="")
        self._redraw_telemetry_plots(values)
        self.root.update_idletasks()

    def load_random_sample(self, target_filter: int | None = None) -> None:
        rows = self._ensure_dataset_loaded()
        if rows:
            if target_filter is not None:
                filtered = [r for r in rows if r[2] == target_filter]
                pool = filtered if filtered else rows
            else:
                pool = rows
            row_num, feats, actual_label = random.choice(pool)
            tag = ""
            if target_filter == 1:
                tag = " [Pulsar]"
            elif target_filter == 0:
                tag = " [Noise]"
            self.load_sample(
                feats,
                actual_label=actual_label,
                source_note=f"HTRU_2.csv Row #{row_num:,}{tag}",
            )
        else:
            feats = [round(random.uniform(lo, hi), 4) for _, _, _, (lo, hi) in ALL_FEATURES]
            self.load_sample(
                feats,
                actual_label=None,
                source_note="Synthetic Random Sample (HTRU_2.csv not found)",
            )

    def load_hard_case(self) -> None:
        rows = self._ensure_dataset_loaded()
        if not rows:
            messagebox.showinfo(
                "Dataset Not Found",
                "HTRU_2.csv is needed to search for borderline/misclassified cases.",
            )
            return

        if self._hard_case_cache is None:
            subset = random.sample(rows, min(1500, len(rows)))
            labeled = [(r_num, feats, lbl) for r_num, feats, lbl in subset if lbl is not None]
            if not labeled:
                self.load_random_sample(None)
                return

            X_raw = np.array([item[1] for item in labeled], dtype=float)
            X_in = self._prepare_matrix(X_raw)
            preds = self.model.predict(X_in)
            probs = self.model.predict_proba(X_in) if hasattr(self.model, "predict_proba") else None

            hard: list[tuple[int, list[float], int]] = []
            for i, (r_num, feats, lbl) in enumerate(labeled):
                is_wrong = int(preds[i]) != lbl
                is_uncertain = probs is not None and float(np.max(probs[i])) < 0.99
                if is_wrong or is_uncertain:
                    hard.append((r_num, feats, lbl))
            self._hard_case_cache = hard

        if self._hard_case_cache:
            r_num, feats, lbl = random.choice(self._hard_case_cache)
            self.load_sample(
                feats,
                actual_label=lbl,
                source_note=f"Hard Case — Row #{r_num:,}",
            )
        else:
            self.load_random_sample(None)

    def _prepare_matrix(self, X_raw: np.ndarray):
        feature_names = getattr(
            self.scaler, "feature_names_in_", getattr(self.model, "feature_names_in_", None)
        )
        if pd is not None and feature_names is not None and len(feature_names) == X_raw.shape[1]:
            X = pd.DataFrame(X_raw, columns=list(feature_names))
        else:
            X = X_raw

        if self.scaler is not None:
            X = self.scaler.transform(X)
        return X

    def _get_neighbor_details(self, X_scaled) -> tuple[str, np.ndarray | None, float | None]:
        estimator = self.model
        X_query = X_scaled

        if hasattr(self.model, "named_steps"):
            steps = list(self.model.named_steps.values())
            estimator = steps[-1]
            for transformer in steps[:-1]:
                X_query = transformer.transform(X_query)

        if not hasattr(estimator, "kneighbors"):
            return "", None, None

        try:
            distances, indices = estimator.kneighbors(X_query)
            dists = distances[0]
            idxs = indices[0]
            y_train = getattr(estimator, "_y", None)
            classes = list(getattr(estimator, "classes_", [0, 1]))

            parts = []
            w_pulsar = 0.0
            w_total = 0.0
            for rank, (d, train_idx) in enumerate(zip(dists, idxs), start=1):
                w = 1.0 / max(1e-4, float(d))
                w_total += w
                if y_train is not None:
                    cls_val = int(classes[int(y_train[train_idx])])
                    if cls_val == 1:
                        w_pulsar += w
                    lbl_txt = "Pulsar" if cls_val == 1 else "Noise"
                    parts.append(f"#{rank} {lbl_txt} (d={d:.2f})")
                else:
                    parts.append(f"#{rank} d={d:.2f}")

            smooth_p1 = (w_pulsar / w_total * 100.0) if (y_train is not None and w_total > 0) else None
            return f"Nearest Training Neighbors (K={len(dists)}):   " + "   •   ".join(parts), idxs, smooth_p1
        except Exception:
            return "", None, None

    def _draw_prob_bar(self, p1: float, bg_color: str, track_color: str, border_color: str) -> None:
        if not hasattr(self, "prob_bar_canvas"):
            return
        c = self.prob_bar_canvas
        c.delete("all")
        c.configure(bg=bg_color)
        w = int(c["width"])
        h = int(c["height"])
        r = self._s(2)

        # Clean pill track
        c.create_rectangle(0, r, w - 1, h - r, fill=track_color, outline=border_color, width=1)

        frac = max(0.0, min(1.0, p1 / 100.0))
        split_x = int(round(frac * (w - 2))) + 1

        # Left fill = Pulsar (Orange), Right fill = Non-Pulsar Noise (Blue)
        if split_x > 1:
            c.create_rectangle(1, r + 1, split_x, h - r - 1, fill="#EA580C", outline="")
        if split_x < w - 1:
            c.create_rectangle(split_x, r + 1, w - 1, h - r - 1, fill="#2563EB", outline="")

        # 50% decision threshold tick mark
        mid_x = w // 2
        c.create_line(mid_x, 0, mid_x, h, fill="#FFFFFF" if self.theme_name == "dark" else "#0F172A", width=1)

    def clear_fields(self) -> None:
        t = THEMES[self.theme_name]
        self._slider_target_vals.clear()
        self._entry_text_cache.clear()
        for key, entry in self.entries.items():
            entry.delete(0, tk.END)
            entry.configure(bg=t["entry_bg"])
            self.z_badges[key].configure(text="—", fg=t["muted"], bg=t["plot_bg"])

        self.current_actual_label = None
        self.current_source_note = None
        self.last_prediction_summary = None

        self.result_border.configure(bg=t["card_border"])
        for widget in (
            self.result_box,
            self.result_title.master,
            self.result_title,
            self.result_badge,
            self.conf_row,
            self.result_conf,
            self.result_explain,
            self.result_truth,
        ):
            widget.configure(bg=t["card_bg"])

        self.result_title.configure(
            text="Ready — Drag sliders, enter values, or click Random",
            fg=t["text"],
        )
        self.result_badge.configure(text="", bg=t["card_bg"])
        self.result_conf.configure(
            text="Confidence scores and probability bar will appear here.",
            fg=t["subtext"],
        )
        if hasattr(self, "prob_bar_canvas"):
            self.prob_bar_canvas.delete("all")
            self.prob_bar_canvas.configure(bg=t["card_bg"])
        self.result_explain.configure(text="")
        self.result_truth.configure(text="")
        self._redraw_telemetry_plots()

    def predict(self, play_sound: bool = True, log_history: bool = True) -> None:
        raw_values: list[float] = []
        out_of_range_count = 0

        for key, label_text, _, (lo, hi) in ALL_FEATURES:
            entry = self.entries[key]
            text = entry.get().strip()
            if not text:
                entry.configure(bg="#FEE2E2")
                entry.focus_set()
                self._show_inline_error(f"Missing numeric value for '{label_text}'.")
                return
            try:
                val = float(text)
            except ValueError:
                entry.configure(bg="#FEE2E2")
                entry.focus_set()
                self._show_inline_error(f"Invalid number '{text}' in '{label_text}'.")
                return

            if val < lo or val > hi:
                out_of_range_count += 1
            raw_values.append(val)

        self._refresh_all_field_visuals()

        X_raw = np.array([raw_values], dtype=float)
        X_in = self._prepare_matrix(X_raw)
        pred = int(self.model.predict(X_in)[0])

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_in)[0]
            classes = list(getattr(self.model, "classes_", [0, 1]))
            p0 = float(probs[classes.index(0)]) * 100.0 if 0 in classes else 0.0
            p1 = float(probs[classes.index(1)]) * 100.0 if 1 in classes else 0.0
        else:
            p1 = 100.0 if pred == 1 else 0.0
            p0 = 100.0 - p1

        primary_conf = p1 if pred == 1 else p0
        explain_text, neighbor_idxs, smooth_p1 = self._get_neighbor_details(X_in)
        bar_p1 = smooth_p1 if smooth_p1 is not None else p1
        prox_suffix = f"   |   Dist-Weighted Pulsar: {smooth_p1:.1f}%" if smooth_p1 is not None else ""

        if pred == 1:
            border_color = "#F97316"
            bg_color = "#FFF7ED" if self.theme_name == "light" else "#2B1408"
            fg_color = "#9A3412" if self.theme_name == "light" else "#FDBA74"
            badge_bg = "#FFEDD5" if self.theme_name == "light" else "#7C2D12"
            track_bg = "#FED7AA" if self.theme_name == "light" else "#431407"
            title_text = "Predicted Class: Pulsar Star (Class 1)"
            short_pred = "Pulsar (Class 1)"
            conf_text = f"Vote — Pulsar: {p1:.1f}%  |  Noise: {p0:.1f}%{prox_suffix}"
        else:
            border_color = "#3B82F6"
            bg_color = "#EFF6FF" if self.theme_name == "light" else "#0C1E3D"
            fg_color = "#1D4ED8" if self.theme_name == "light" else "#93C5FD"
            badge_bg = "#DBEAFE" if self.theme_name == "light" else "#1E3A8A"
            track_bg = "#BFDBFE" if self.theme_name == "light" else "#172554"
            title_text = "Predicted Class: Non-Pulsar / RFI Noise (Class 0)"
            short_pred = "Non-Pulsar (Class 0)"
            conf_text = f"Vote — Noise: {p0:.1f}%  |  Pulsar: {p1:.1f}%{prox_suffix}"

        if out_of_range_count > 0:
            warn = f"⚠ {out_of_range_count} feature(s) outside HTRU2 bounds"
            explain_text = f"{explain_text}   |   {warn}" if explain_text else warn

        if self.current_actual_label is not None:
            actual_name = (
                "Pulsar Star (Class 1)"
                if self.current_actual_label == 1
                else "Non-Pulsar / RFI Noise (Class 0)"
            )
            matched = pred == self.current_actual_label
            verdict = "Match ✓" if matched else "Mismatch ✗"
            source_prefix = f"{self.current_source_note}   |   " if self.current_source_note else ""
            truth_text = f"{source_prefix}Ground Truth: {actual_name}   —   {verdict}"
            badge_text = "MATCH ✓" if matched else "MISMATCH ✗"
            history_truth = (
                f"{'Pulsar (1)' if self.current_actual_label == 1 else 'Noise (0)'} — {verdict}"
            )
        elif self.current_source_note:
            truth_text = f"Source: {self.current_source_note}"
            badge_text = f"{primary_conf:.1f}% CONF"
            history_truth = self.current_source_note
        else:
            truth_text = ""
            badge_text = f"{primary_conf:.1f}% CONF"
            history_truth = "Manual Input"

        self.result_border.configure(bg=border_color)
        for widget in (
            self.result_box,
            self.result_title.master,
            self.result_title,
            self.conf_row,
            self.result_conf,
            self.result_explain,
            self.result_truth,
        ):
            widget.configure(bg=bg_color)

        self.result_title.configure(text=title_text, fg=fg_color)
        self.result_badge.configure(text=badge_text, fg=fg_color, bg=badge_bg)
        self.result_conf.configure(text=conf_text, fg=fg_color)
        self._draw_prob_bar(bar_p1, bg_color, track_bg, border_color)
        self.result_explain.configure(text=explain_text, fg=fg_color)
        self.result_truth.configure(text=truth_text, fg=fg_color)

        self.last_prediction_summary = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model_label,
            "source": self.current_source_note or "Manual Input",
            "values": raw_values,
            "title": title_text,
            "conf": conf_text,
            "explain": explain_text,
            "truth": truth_text,
        }

        self._redraw_telemetry_plots(raw_values, pred, neighbor_idxs)

        if play_sound:
            self._play_pulsar_beacon(is_pulsar=(pred == 1))

        if log_history:
            self._append_history(
                source=self.current_source_note or "Manual Input",
                prediction=short_pred,
                confidence=f"{primary_conf:.1f}%",
                truth=history_truth,
                values=raw_values,
                actual_label=self.current_actual_label,
            )

    def log_and_ping(self) -> None:
        """Record the current prediction into Session Prediction Log and trigger beacon."""
        self.predict(play_sound=False, log_history=False)
        summary = self.last_prediction_summary
        if summary is None:
            return
        pred_cls = 1 if "Class 1" in summary["title"] else 0
        short_pred = "Pulsar (Class 1)" if pred_cls == 1 else "Non-Pulsar (Class 0)"
        conf_str = f"{max(0.0, min(100.0, float(summary['conf'].split(':')[1].split('%')[0]))):.1f}%"
        try:
            # Extract primary confidence cleanly from probabilities
            vals = summary["values"]
            X_in = self._prepare_matrix(np.array([vals], dtype=float))
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X_in)[0]
                classes = list(getattr(self.model, "classes_", [0, 1]))
                p1 = float(probs[classes.index(1)]) * 100.0 if 1 in classes else 0.0
                p0 = float(probs[classes.index(0)]) * 100.0 if 0 in classes else 0.0
                conf_str = f"{(p1 if pred_cls == 1 else p0):.1f}%"
        except Exception:
            pass

        self._append_history(
            source=summary["source"],
            prediction=short_pred,
            confidence=conf_str,
            truth=summary["truth"] or summary["source"],
            values=summary["values"],
            actual_label=self.current_actual_label,
            allow_duplicate=True,
        )
        self._play_pulsar_beacon(is_pulsar=(pred_cls == 1))

    def save_snapshot(self) -> None:
        if self.last_prediction_summary is None:
            self.predict(play_sound=False, log_history=False)
        if self.last_prediction_summary is None:
            return

        s = self.last_prediction_summary
        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.base_dir / f"pulsar_snapshot_{ts_file}.txt"

        is_pulsar = "Class 1" in s["title"]
        verdict_simple = (
            "PULSAR STAR (A real spinning neutron star sending out regular pulses)"
            if is_pulsar
            else "NON-PULSAR / RADIO NOISE (Likely everyday interference or background space static, not a pulsar)"
        )
        what_it_means = (
            "In everyday terms, the model sees a signal pattern that looks like a spinning cosmic "
            "lighthouse sweeping a radio beam past Earth."
            if is_pulsar
            else "In everyday terms, this signal behaves more like ordinary radio interference (RFI) "
            "or background static rather than a genuine repeating pulsar beam."
        )

        plain_feature_guides = {
            "Mean_IP": (
                "Average Pulse Brightness",
                "Measures the overall average level of the folded signal across one spin cycle.",
            ),
            "Std_IP": (
                "Pulse Spread / Width",
                "Shows how wide or spread out the signal values are around their average.",
            ),
            "Kurtosis_IP": (
                "Pulse Peak Sharpness",
                "Tells us whether the signal has a sharp, pointy spike (higher) or is flatter/broader (lower).",
            ),
            "Skewness_IP": (
                "Pulse Lean / Asymmetry",
                "Shows whether the signal leans or has a longer tail on one side rather than being balanced.",
            ),
            "Mean_DMSNR": (
                "Average Signal-to-Noise Strength",
                "Measures the average strength of the signal compared to background noise across dispersion settings.",
            ),
            "Std_DMSNR": (
                "Signal-to-Noise Variation",
                "Shows how much the signal strength jumps up and down across dispersion steps.",
            ),
            "Kurtosis_DMSNR": (
                "Signal-to-Noise Spike Sharpness",
                "Indicates whether there is a distinct peak in signal strength versus flat background noise.",
            ),
            "Skewness_DMSNR": (
                "Signal-to-Noise Tail Stretch",
                "Shows if high-strength readings stretch out into a long one-sided tail.",
            ),
        }

        stats = self._get_means_stds()
        lines = [
            "==========================================================================",
            "  PULSAR SIGNAL SNAPSHOT — EASY-TO-UNDERSTAND REPORT FOR BEGINNERS",
            "==========================================================================",
            "",
            "1. THE BOTTOM LINE (IN PLAIN ENGLISH)",
            "--------------------------------------------------------------------------",
            f"  What the AI found : {verdict_simple}",
            f"  Confidence score  : {s['conf']}",
            f"  What this means   : {what_it_means}",
        ]
        if s["truth"]:
            lines.append(f"  Check vs. Known   : {s['truth']}")

        lines.extend([
            "",
            "2. QUICK BACKGROUND FOR NEWCOMERS",
            "--------------------------------------------------------------------------",
            "  * What is a pulsar? A pulsar is a dense, fast-spinning star remnant that shoots",
            "    beams of radio waves into space—like a lighthouse rotating in the dark.",
            "  * What is noise (RFI)? Radio telescopes pick up lots of interference from",
            "    satellites, radar, electronics, and space background that are NOT pulsars.",
            "  * What does Confidence mean? It shows how strongly the AI model's decision is",
            "    backed by similar examples from the dataset (closer to 100% = stronger match).",
            "",
            "3. THE 8 SIGNAL MEASUREMENTS EXPLAINED SIMPLY",
            "--------------------------------------------------------------------------",
        ])

        for idx, ((key, tech_label, _, _), val) in enumerate(zip(ALL_FEATURES, s["values"])):
            plain_name, plain_desc = plain_feature_guides.get(
                key, (tech_label, "A measurement taken from the telescope signal.")
            )
            z_note = "Compared to typical signals: normal/average range."
            z_suffix = ""
            if stats is not None:
                means, stds = stats
                z = (val - means[idx]) / stds[idx]
                z_suffix = f" [Z-score: {z:+.2f}σ]"
                abs_z = abs(z)
                if abs_z < 1.0:
                    z_note = "Typical range (close to average for this dataset)."
                elif abs_z < 2.0:
                    direction = "higher" if z > 0 else "lower"
                    z_note = f"Moderately {direction} than the typical average."
                else:
                    direction = "much higher" if z > 0 else "much lower"
                    z_note = f"Standout value — {direction} than most signals in the dataset."

            lines.extend([
                f"  {idx + 1}. {plain_name} ({key}): {val:.4f}{z_suffix}",
                f"     What it measures : {plain_desc}",
                f"     How to read it   : {z_note}",
                "",
            ])

        lines.extend([
            "4. TECHNICAL DETAILS (FOR REFERENCE)",
            "--------------------------------------------------------------------------",
            f"  Created On : {s['timestamp']}",
            f"  AI Model   : {s['model']}",
            f"  Data Source: {s['source']}",
        ])
        if s["explain"]:
            lines.append(f"  Neighbors  : {s['explain']}")
        lines.append("==========================================================================")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        messagebox.showinfo(
            "Beginner-Friendly Snapshot Saved",
            f"Easy-to-read report saved to:\n{out_path.name}",
        )

    def _show_inline_error(self, message: str) -> None:
        err_bg = "#FEF2F2" if self.theme_name == "light" else "#3B0D0D"
        err_fg = "#B91C1C" if self.theme_name == "light" else "#FCA5A5"
        err_sub = "#991B1B" if self.theme_name == "light" else "#FECACA"
        err_badge = "#FEE2E2" if self.theme_name == "light" else "#7F1D1D"
        self.result_border.configure(bg="#EF4444")
        for widget in (
            self.result_box,
            self.result_title.master,
            self.result_title,
            self.conf_row,
            self.result_conf,
            self.result_explain,
            self.result_truth,
        ):
            widget.configure(bg=err_bg)
        self.result_title.configure(text="Input Check Required", fg=err_fg)
        self.result_badge.configure(text="INVALID", fg=err_fg, bg=err_badge)
        self.result_conf.configure(text=message, fg=err_sub)
        if hasattr(self, "prob_bar_canvas"):
            self.prob_bar_canvas.delete("all")
            self.prob_bar_canvas.configure(bg=err_bg)
        self.result_explain.configure(text="", fg=err_sub)
        self.result_truth.configure(text="", fg=err_sub)

    def _append_history(
        self,
        source: str,
        prediction: str,
        confidence: str,
        truth: str,
        values: list[float],
        actual_label: int | None,
        allow_duplicate: bool = False,
    ) -> None:
        if not allow_duplicate and self.history_records:
            last = self.history_records[0]
            if last["values"] == values and last["source"] == source:
                return

        record = {
            "source": source,
            "prediction": prediction,
            "confidence": confidence,
            "truth": truth,
            "values": list(values),
            "actual_label": actual_label,
        }
        self.history_records.insert(0, record)
        self._refresh_history_tree()

    def _refresh_history_tree(self) -> None:
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        total = len(self.history_records)
        for idx, rec in enumerate(self.history_records):
            row_id = str(idx)
            self.history_tree.insert(
                "",
                "end",
                iid=row_id,
                values=(total - idx, rec["source"], rec["prediction"], rec["confidence"], rec["truth"]),
            )

    def _on_history_select(self, _event=None) -> None:
        sel = self.history_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.history_records):
            rec = self.history_records[idx]
            self.load_sample(
                rec["values"],
                actual_label=rec["actual_label"],
                source_note=rec["source"],
            )

    def _clear_history(self) -> None:
        self.history_records.clear()
        self._refresh_history_tree()

    def run_batch_csv(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select CSV File with 8 Signal Features",
            initialdir=str(self.base_dir),
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        in_path = Path(file_path)
        rows_feats: list[list[float]] = []
        raw_rows: list[list[str]] = []
        has_header = False
        header_row: list[str] = []
        true_labels: list[int] = []

        try:
            with open(in_path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if not row or len(row) < 8:
                        continue
                    try:
                        feats = [float(val.strip()) for val in row[:8]]
                    except ValueError:
                        if idx == 0:
                            has_header = True
                            header_row = row
                            continue
                        raise
                    rows_feats.append(feats)
                    raw_rows.append(row)
                    if len(row) > 8 and row[8].strip() != "":
                        try:
                            true_labels.append(int(float(row[8].strip())))
                        except ValueError:
                            pass
        except Exception as exc:
            messagebox.showerror("CSV Read Error", f"Could not parse CSV file:\n{exc}")
            return

        if not rows_feats:
            messagebox.showwarning("Empty Dataset", "No valid 8-feature numeric rows were found in that CSV.")
            return

        X_raw = np.array(rows_feats, dtype=float)
        X_in = self._prepare_matrix(X_raw)
        preds = self.model.predict(X_in)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_in)
            classes = list(getattr(self.model, "classes_", [0, 1]))
            p1_idx = classes.index(1) if 1 in classes else 0
            p1_scores = probs[:, p1_idx]
        else:
            p1_scores = np.where(preds == 1, 1.0, 0.0)

        out_path = in_path.with_name(f"{in_path.stem}_predictions.csv")
        default_headers = [f[0] for f in ALL_FEATURES] + (
            ["Actual_Class"] if len(raw_rows[0]) > 8 else []
        )

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            base_hdr = header_row if has_header else default_headers[: len(raw_rows[0])]
            writer.writerow(base_hdr + ["Predicted_Class", "Predicted_Label", "Pulsar_Probability"])
            for orig, pred_val, prob_val in zip(raw_rows, preds, p1_scores):
                p_int = int(pred_val)
                lbl_str = "Pulsar Star" if p_int == 1 else "Non-Pulsar (Noise)"
                writer.writerow(orig + [p_int, lbl_str, f"{float(prob_val):.4f}"])

        n_total = len(preds)
        n_pulsar = int(np.sum(preds == 1))
        n_noise = n_total - n_pulsar

        summary = (
            f"Processed {n_total:,} signals from {in_path.name}:\n\n"
            f"  • Predicted Pulsar Stars (Class 1): {n_pulsar:,} ({n_pulsar / n_total * 100:.1f}%)\n"
            f"  • Predicted Non-Pulsar Noise (Class 0): {n_noise:,} ({n_noise / n_total * 100:.1f}%)\n"
        )
        if len(true_labels) == n_total:
            acc = float(np.mean(np.array(true_labels) == preds)) * 100.0
            summary += f"  • Overall Accuracy vs. Ground Truth: {acc:.2f}%\n"

        summary += f"\nSaved results to:\n{out_path.name}"
        messagebox.showinfo("Batch Prediction Complete", summary)


if __name__ == "__main__":
    enable_high_dpi()
    root = tk.Tk()
    app = PulsarClassifierApp(root)
    root.mainloop()