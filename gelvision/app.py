import sys
import os
from pathlib import Path
import time

# Ensure root directory (GelVision) is in the Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from io import BytesIO
import threading
from typing import Dict, Any, List, Optional

from gelvision.core.dish_detector import detect_dish
from gelvision.core.segmenter import segment_fragments, detect_parent_gel
from gelvision.core.kinetic_detector import detect_rupture_events, find_stable_baseline_frame
from gelvision.core.video_streamer import VideoStreamer
from gelvision.core.file_picker import pick_video_file, get_recent_videos
from gelvision.core.lineage_tree import RuptureTree, FragmentNode, extract_thumbnail
from gelvision.core.tracker import LineageTracker
from gelvision.components.live_chart import live_kinetic_chart
from gelvision.core.flicker_calibrator import calibrate_flicker, FlickerModel, build_reference_mask

st.set_page_config(page_title="GelVision | Szczepanski Polymer Lab", layout="wide", initial_sidebar_state="expanded")

# --- Load Custom CSS & Theme ---
css_path = ROOT_DIR / "gelvision" / "assets" / "style.css"
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

logo_path = ROOT_DIR / "gelvision" / "assets" / "logo.png"

class ScanBackgroundWorker:
    """Thread-safe background controller for video rupture scanning and lineage tracking."""
    def __init__(self, video_path: str, center: tuple, radius: int, scale: float,
                 baseline_sec: float, sample_rate: float, threshold_sigma: float,
                 max_shock_delta: float, min_area_mm2: float, chrominance_offset: float,
                 dish_margin_pct: float, quick_scan: bool, parent_gel: dict, baseline_frame: np.ndarray):
        self.video_path = video_path
        self.center = center
        self.radius = radius
        self.scale = scale
        self.baseline_sec = baseline_sec
        self.sample_rate = sample_rate
        self.threshold_sigma = threshold_sigma
        self.max_shock_delta = max_shock_delta
        self.min_area_mm2 = min_area_mm2
        self.chrominance_offset = chrominance_offset
        self.dish_margin_pct = dish_margin_pct
        self.quick_scan = quick_scan
        self.parent_gel = parent_gel
        self.baseline_frame = baseline_frame

        self.tracker = LineageTracker(scale=scale)
        parent_dict = parent_gel.copy()
        parent_dict['birth_time'] = baseline_sec
        self.tracker.initialize_parent(parent_dict, baseline_frame)

        self.lock = threading.Lock()
        self.pause_event = threading.Event()
        self.pause_event.set()  # Set means running; clear means paused
        self.stop_requested = False
        self.is_finished = False
        self.is_paused = False
        self.status_message = "Initializing scan..."
        self.calibration_phase = True  # True while running flicker calibration
        self.flicker_model: Optional[FlickerModel] = None
        self.flicker_summary: Optional[dict] = None

        self.time_data: List[float] = []
        self.delta_data: List[float] = []
        self.delta_raw_data: List[float] = []
        self.thresh_data: List[float] = []
        self.frame_indices: List[int] = []
        self.area_time: List[float] = [baseline_sec]
        self.area_data: List[float] = [parent_gel['area_mm2']]
        self.events_found: List[float] = []
        self.candidate_events: List[dict] = []
        
        self.progress = 0.0
        self.curr_time = baseline_sec
        self.curr_delta = 0.0
        self.curr_threshold = 2.8
        self.curr_frame = 0
        self.total_frames = 0
        self.total_duration = 0.0
        self.start_wall_time = 0.0
        self.paused_duration_total = 0.0
        self.fps_proc = 0.0
        self.eta = 0.0

        self.final_results: Optional[dict] = None

    def toggle_pause(self):
        with self.lock:
            if self.is_paused:
                self.pause_event.set()
                self.is_paused = False
            else:
                self.pause_event.clear()
                self.is_paused = True

    def request_stop(self):
        with self.lock:
            self.stop_requested = True
            self.pause_event.set()  # Unpause so loop can exit cleanly

    def run(self):
        self.start_wall_time = time.time()
        last_area_sample = 0.0

        # === PHASE 1: FLICKER CALIBRATION (pre-rupture, water-only annulus) ===
        with self.lock:
            self.calibration_phase = True
            self.status_message = "Phase 1: Measuring light and camera oscillations (flicker calibration)..."

        try:
            gel_contour = self.parent_gel.get('contour', None)
            flicker = calibrate_flicker(
                video_path=self.video_path,
                baseline_frame=self.baseline_frame,
                center=self.center,
                radius=self.radius,
                parent_gel_contour=gel_contour,
                baseline_sec=self.baseline_sec,
                dish_margin_frac=(self.dish_margin_pct / 100.0),
                calibration_window_sec=15.0
            )
        except Exception:
            flicker = None

        with self.lock:
            self.flicker_model = flicker
            self.flicker_summary = flicker.to_summary_dict() if flicker else {}
            self.calibration_phase = False
            self.status_message = "Phase 2: Kinetic rupture analysis..."

        # === PHASE 2: KINETIC RUPTURE ANALYSIS ===
        generator = detect_rupture_events(
            self.video_path, self.center, self.radius,
            start_time=self.baseline_sec,
            sample_rate=self.sample_rate,
            threshold_sigma=self.threshold_sigma,
            max_delta_threshold=self.max_shock_delta,
            use_grab=True,
            flicker_model=flicker
        )

        with VideoStreamer(self.video_path) as streamer_info:
            self.total_duration = streamer_info.duration

        for update in generator:
            if self.stop_requested:
                break

            # Handle Pause wait loop
            if not self.pause_event.is_set():
                p_start = time.time()
                self.pause_event.wait()
                self.paused_duration_total += (time.time() - p_start)

            if update['is_complete']:
                with self.lock:
                    self.candidate_events = update.get('candidate_events', [])
                    self.curr_threshold = update.get('threshold', self.curr_threshold)
                break

            t_sec = update['time']
            delta = update['delta']
            events = update['events_found']
            dyn_thresh = update['threshold']
            curr_f = update['current_frame']
            tot_f = update['total_frames']

            # Area sampling every 20s
            if (t_sec - last_area_sample) >= 20.0:
                with VideoStreamer(self.video_path) as streamer_sample:
                    sample_f = streamer_sample.get_frame_at_sec(t_sec)
                if sample_f is not None:
                    active_cnt = len(self.tracker.tree.get_active_fragments())
                    frags, _ = segment_fragments(
                        sample_f, self.center, self.radius, self.scale,
                        min_area_mm2=self.min_area_mm2,
                        chrominance_offset=self.chrominance_offset,
                        max_dish_radius_frac=(self.dish_margin_pct / 100.0),
                        parent_gel=self.parent_gel,
                        previous_pieces_count=active_cnt,
                        max_new_pieces=2
                    )
                    raw_a = sum(f['area_mm2'] for f in frags) if frags else 0.0
                    parent_a = self.parent_gel['area_mm2']
                    with self.lock:
                        prev_a = self.area_data[-1] if self.area_data else parent_a
                        if raw_a >= (parent_a * 0.70) and raw_a <= (prev_a * 2.2):
                            tot_a = raw_a
                        else:
                            tot_a = prev_a
                        self.area_time.append(t_sec)
                        self.area_data.append(tot_a)
                last_area_sample = t_sec

            now = time.time()
            elapsed_wall = max(0.0, now - self.start_wall_time - self.paused_duration_total)
            scanned_sec = max(0.1, t_sec - self.baseline_sec)
            fps_proc = (scanned_sec * 30.0) / elapsed_wall if elapsed_wall > 0 else 0
            eta = (self.total_duration - t_sec) / (fps_proc / 30.0) if fps_proc > 0 else 0

            with self.lock:
                self.progress = min(1.0, update['progress'])
                self.curr_time = t_sec
                self.curr_delta = delta
                self.curr_threshold = dyn_thresh
                self.curr_frame = curr_f
                self.total_frames = tot_f
                self.events_found = events
                self.time_data.append(t_sec)
                self.delta_data.append(delta)
                self.delta_raw_data.append(update.get('delta_raw', delta))
                self.thresh_data.append(dyn_thresh)
                self.frame_indices.append(curr_f)
                self.fps_proc = fps_proc
                self.eta = eta

        # Post-processing: Lineage tracking on confirmed events
        with self.lock:
            final_events = list(self.events_found)
            if not final_events and self.time_data:
                final_events = [t for t, d in zip(self.time_data, self.delta_data) if d > self.curr_threshold and d <= self.max_shock_delta]
            t_first = final_events[0] if final_events else None

        event_cards = []
        with VideoStreamer(self.video_path) as streamer:
            curr_cnt = 1
            for i, et in enumerate(final_events):
                post_frame = streamer.get_frame_at_sec(min(self.total_duration, et + 2.0))
                if post_frame is not None:
                    expected_seeds = [node.centroid for node in self.tracker.tree.get_active_fragments()]
                    fragments, _ = segment_fragments(
                        post_frame, self.center, self.radius, self.scale,
                        min_area_mm2=self.min_area_mm2,
                        chrominance_offset=self.chrominance_offset,
                        max_dish_radius_frac=(self.dish_margin_pct / 100.0),
                        parent_gel=self.parent_gel,
                        previous_pieces_count=curr_cnt,
                        max_new_pieces=2,
                        expected_seeds=expected_seeds
                    )
                    fission_res = self.tracker.process_rupture_event(
                        event_id=i + 1,
                        time_sec=et,
                        candidate_fragments=fragments,
                        frame_rgb=post_frame
                    )
                    ov = post_frame.copy()
                    limit_radius = int(self.radius * (self.dish_margin_pct / 100.0))
                    cv2.circle(ov, self.center, limit_radius, (255, 140, 0), 2)
                    for f in fragments:
                        cv2.drawContours(ov, [f['contour']], -1, PINK_BGR, 3)
                        cx, cy = int(f['centroid'][0]), int(f['centroid'][1])
                        cv2.putText(ov, f"#{f['id']} ({f['area_mm2']:.1f} mm²)", (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PINK_BGR, 2)

                    parent_lbl = fission_res[0] if fission_res else "None"
                    daughter_lbls = [d.id for d in fission_res[1]] if fission_res else []
                    event_cards.append({
                        'event_id': i + 1,
                        'time': et,
                        'overlay': ov,
                        'new_pieces': max(0, len(fragments) - curr_cnt),
                        'total_pieces': len(fragments),
                        'total_area': sum(f['area_mm2'] for f in fragments),
                        'parent_cleaved': parent_lbl,
                        'daughters_created': daughter_lbls
                    })
                    curr_cnt = len(fragments)

            # Final equilibrium census
            final_frame = streamer.get_frame_at_sec(max(0.0, self.total_duration - 0.5))
            if final_frame is not None:
                final_seeds = [node.centroid for node in self.tracker.tree.get_active_fragments()]
                eq_fragments, _ = segment_fragments(
                    final_frame, self.center, self.radius, self.scale,
                    min_area_mm2=self.min_area_mm2,
                    chrominance_offset=self.chrominance_offset,
                    max_dish_radius_frac=(self.dish_margin_pct / 100.0),
                    parent_gel=self.parent_gel,
                    expected_seeds=final_seeds
                )
                active_nodes = self.tracker.tree.get_active_fragments()
                for idx, an in enumerate(active_nodes):
                    if idx < len(eq_fragments):
                        an.area_mm2 = eq_fragments[idx]['area_mm2']
                        an.area_px = eq_fragments[idx]['area_px']

        with self.lock:
            self.final_results = {
                'time_array': list(self.time_data),
                'diff_array': list(self.delta_data),
                'diff_array_raw': list(self.delta_raw_data) if self.delta_raw_data else list(self.delta_data),
                'threshold_array': list(self.thresh_data),
                'frame_indices': list(self.frame_indices),
                'threshold': self.curr_threshold,
                'max_threshold': self.max_shock_delta,
                'final_events': final_events,
                'candidate_events': list(self.candidate_events),
                'area_time': list(self.area_time),
                'area_data': list(self.area_data),
                't_first': t_first,
                'total_duration': self.total_duration,
                'tracker': self.tracker,
                'event_cards': event_cards,
                'center': self.center,
                'radius': self.radius,
                'scale': self.scale,
                'parent_gel': self.parent_gel,
                'flicker_summary': self.flicker_summary or {}
            }
            self.is_finished = True
PINK_BGR = (253, 15, 253)
PINK_HEX = "#FD0FFD"

@st.cache_data(show_spinner=False)
def render_figure_bytes(fig_dict: dict, fmt: str, width: int, height: int, scale: int = 1):
    """Caches headless Kaleido rendering so figures are converted to PNG/SVG only once upon export request."""
    fig = go.Figure(fig_dict)
    return fig.to_image(format=fmt, width=width, height=height, scale=scale)

@st.cache_data(show_spinner=False)
def get_cached_dish_geometry(v_path: str):
    """Caches dish center, radius, scale, and duration so video is inspected only once per file."""
    with VideoStreamer(v_path) as streamer:
        dur = streamer.duration
        f0 = streamer.get_frame_at_sec(0)
        c, r, sc = detect_dish(f0)
        return (int(c[0]), int(c[1])), int(r), float(sc), float(dur)

@st.cache_data(show_spinner=False)
def get_cached_baseline_frame(v_path: str, sec: float):
    """Caches extracted baseline frame at a given timestamp to make scrub slider instant."""
    with VideoStreamer(v_path) as streamer:
        return streamer.get_frame_at_sec(sec)

def format_eta_timer(seconds: float) -> str:
    """Formats ETA seconds into HH:MM:SS or MM:SS timer layout."""
    if seconds <= 0:
        return "00:00"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

# --- Sidebar Controls ---
with st.sidebar:
    if logo_path.exists():
        st.image(str(logo_path), width=130)
    
    st.header("Controls & Parameters", anchor=False)
    assay_type = st.selectbox("Assay Module", ["Rupture (Video Kinetics)", "Rupture (Image)"])
    st.divider()
    
    st.subheader("Kinetics & Sensitivity", anchor=False)
    quick_scan = st.toggle(
        "Quick Scan (Testing Only)",
        value=False,
        help="Fast screening mode. Samples video every 5s with sequential hardware skipping. Completes scans in ~1-2 minutes for quick preview."
    )
    
    if quick_scan:
        st.caption("*Quick Scan active: 5s intervals, sequential frame skipping enabled.*")
        scan_sample_rate = 0.2  # 1 frame every 5 seconds
    else:
        sampling_interval = st.select_slider(
            "Video Sampling Interval",
            options=[2.0, 1.0, 0.5],
            value=1.0,
            format_func=lambda s: f"Every {s}s ({'Fast 2x' if s==2.0 else 'Standard' if s==1.0 else 'High-Precision'})",
            help="Analyzing every 2.0s processes half as many frames, cutting analysis time in half with zero loss in cleavage detection."
        )
        scan_sample_rate = 1.0 / float(sampling_interval)
    
    noise_threshold_sens = st.slider(
        "Noise Threshold Sensitivity", 
        min_value=1.0, max_value=4.0, value=1.75, step=0.25,
        help="MAD multiplier. Values around 1.5-2.0 reliably detect micro-ruptures (~2.8-3.0 Δ) without overshooting from uncurling oscillations. Higher values (3.0+) are strict."
    )
    max_shock_delta = st.slider(
        "Shock Ceiling (Mean Δ)", 
        min_value=10.0, max_value=100.0, value=35.0, step=2.5,
        help="Filters out spatulas, hands, and camera/table bumps."
    )
    
    st.divider()
    st.subheader("Segmentation Parameters", anchor=False)
    min_area_mm2 = st.slider("Min Fragment Size (mm²)", min_value=0.5, max_value=25.0, value=3.0, step=0.5)
    st.caption(f"Rejects light artifacts & dust smaller than {min_area_mm2:.1f} mm².")
    dish_margin_pct = st.slider("Dish Boundary Limit (%)", min_value=50, max_value=95, value=78, step=1)
    st.caption("Trims outer meniscus ring & glass rim reflections.")
    chrominance_offset = st.slider("Chrominance Offset", 0.0, 15.0, 6.0, 0.5)

# --- Dynamic Native Header ---
col_logo, col_heading = st.columns([0.08, 0.92], vertical_alignment="center")
with col_logo:
    if logo_path.exists():
        st.image(str(logo_path), width=65)
with col_heading:
    st.markdown(
        f"<h1 style='margin:0; font-size:1.75rem; font-weight:700; color:#0F172A;'>"
        f"GelVision <span style='color:#7030A0; font-weight:400;'>| {assay_type}</span></h1>"
        f"<p style='margin:2px 0 0 0; color:#64748B; font-weight:500; font-size:0.95rem;'>"
        f"By M. Reed Blocksome, <strong style='color:#18453B;'>Szczepanski Group</strong></p>",
        unsafe_allow_html=True
    )
st.divider()

# --- Session State Initialization ---
if 'selected_video_path' not in st.session_state:
    st.session_state.selected_video_path = ""

if 'last_video_analyzed' not in st.session_state:
    st.session_state.last_video_analyzed = ""

if 'baseline_time' not in st.session_state:
    st.session_state.baseline_time = 0.0

if 'kinetic_results' not in st.session_state:
    st.session_state.kinetic_results = None

if 'inspected_fragment_id' not in st.session_state:
    st.session_state.inspected_fragment_id = None

if 'scan_active' not in st.session_state:
    st.session_state.scan_active = False

if 'scan_paused' not in st.session_state:
    st.session_state.scan_paused = False

if 'scan_stopped' not in st.session_state:
    st.session_state.scan_stopped = False

if 'scan_context' not in st.session_state:
    st.session_state.scan_context = None

def handle_browse_video():
    path = pick_video_file()
    if path:
        st.session_state.selected_video_path = path

# ==========================================
# MODULE 1: RUPTURE (VIDEO KINETICS)
# ==========================================
if assay_type == "Rupture (Video Kinetics)":
    st.subheader("Step 1: Select Video", anchor=False)
    
    col_browse, col_recent = st.columns([1, 2.5])
    with col_browse:
        st.button("Browse Files...", icon=":material/folder_open:", on_click=handle_browse_video, type="primary", use_container_width=True)
    
    with col_recent:
        recent_vids = get_recent_videos(str(ROOT_DIR.parent))
        options = ["-- Choose from detected workspace videos --"] + recent_vids
        
        current_idx = 0
        if st.session_state.selected_video_path in recent_vids:
            current_idx = recent_vids.index(st.session_state.selected_video_path) + 1
            
        def on_recent_change():
            sel = st.session_state.recent_select
            if sel != "-- Choose from detected workspace videos --":
                st.session_state.selected_video_path = sel

        st.selectbox("Detected Videos", options, index=current_idx, key="recent_select", on_change=on_recent_change, label_visibility="collapsed")

    video_path = st.text_input("Selected Video Path", value=st.session_state.selected_video_path)
    if video_path != st.session_state.selected_video_path:
        st.session_state.selected_video_path = video_path
        st.session_state.kinetic_results = None
        st.session_state.inspected_fragment_id = None
    
    if video_path and os.path.exists(video_path):
        st.success(f"Selected file: {os.path.basename(video_path)}")
        
        # --- STEP 2: BASELINE CALIBRATION & PARENT GEL CONFIRMATION ---
        st.divider()
        st.subheader("Step 2: Baseline Calibration & Parent Gel Confirmation", anchor=False)
        st.markdown(
            "Inspect and confirm that GelVision has accurately locked onto the **unruptured Parent Gel** "
            "(outlined in pink) and that any loading spatula has completely exited the dish."
        )

        center, radius, scale, total_duration = get_cached_dish_geometry(video_path)

        # Auto-detect calm settling timestamp if video just changed
        if st.session_state.last_video_analyzed != video_path:
            with st.spinner("Scanning initial video frames to detect when dish calms (post-spatula)..."):
                auto_time, _ = find_stable_baseline_frame(
                    video_path, center, radius,
                    search_seconds=min(30.0, total_duration),
                    shock_delta_threshold=max_shock_delta * 0.75
                )
                st.session_state.baseline_time = float(round(auto_time, 1))
                st.session_state.last_video_analyzed = video_path

        col_calib_ctl, col_calib_prev = st.columns([1.1, 1.4])

        with col_calib_ctl:
            baseline_sec = st.slider(
                "Baseline Calibration Timestamp (s)",
                min_value=0.0,
                max_value=min(60.0, float(total_duration)),
                value=float(st.session_state.baseline_time),
                step=0.5,
                help="Choose a timestamp immediately after the spatula exits and the fluid becomes still."
            )
            st.session_state.baseline_time = baseline_sec

            baseline_frame = get_cached_baseline_frame(video_path, baseline_sec)
            
            parent_gel = None
            if baseline_frame is not None:
                parent_gel = detect_parent_gel(
                    baseline_frame, center, radius, scale,
                    chrominance_offset=chrominance_offset,
                    max_dish_radius_frac=(dish_margin_pct / 100.0)
                )
                if parent_gel is None:
                    frags, _ = segment_fragments(
                        baseline_frame, center, radius, scale,
                        min_area_mm2=min_area_mm2,
                        chrominance_offset=chrominance_offset,
                        max_dish_radius_frac=(dish_margin_pct / 100.0)
                    )
                    if frags:
                        parent_gel = max(frags, key=lambda f: f['area_mm2'])

            if parent_gel is not None:
                st.success("Parent Hydrogel Identified (Specimen #1)")
                
                # Compact neat table for specimen metrics
                metrics_df = pd.DataFrame([
                    {"Parameter": "Initial Area", "Value": f"{parent_gel['area_mm2']:.2f} mm²"},
                    {"Parameter": "Circularity", "Value": f"{parent_gel['circularity']:.3f}"},
                    {"Parameter": "Dish Scale", "Value": f"{scale:.1f} px/mm"},
                    {"Parameter": "Dish Radius", "Value": f"{radius} px"}
                ])
                st.dataframe(metrics_df, hide_index=True, use_container_width=True)

                start_scan = st.button(
                    "Confirm & Run Scan",
                    icon=":material/check_circle:",
                    type="primary",
                    use_container_width=True
                )
            else:
                st.warning(
                    "No intact parent gel detected at this timestamp. "
                    "Adjust the timestamp slider to when the gel has settled in the dish."
                )
                start_scan = False

        with col_calib_prev:
            if baseline_frame is not None:
                calib_overlay = baseline_frame.copy()
                limit_radius = int(radius * (dish_margin_pct / 100.0))
                cv2.circle(calib_overlay, center, limit_radius, (255, 140, 0), 2)
                
                if parent_gel is not None:
                    cv2.drawContours(calib_overlay, [parent_gel['contour']], -1, PINK_BGR, 3)
                    cx, cy = int(parent_gel['centroid'][0]), int(parent_gel['centroid'][1])
                    cv2.drawMarker(calib_overlay, (cx, cy), PINK_BGR, cv2.MARKER_CROSS, 20, 2)
                    label = f"Specimen #1 ({parent_gel['area_mm2']:.1f} mm²)"
                    cv2.putText(calib_overlay, label, (cx - 30, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.85, PINK_BGR, 2)
                
                st.image(calib_overlay, caption=f"Baseline Frame at t = {baseline_sec:.1f}s (Pink = Parent Gel, Orange = Dish Boundary)", use_container_width=True)

        # --- STEP 3: RUN KINETIC ANALYSIS & TRACKING ---
        if start_scan and parent_gel is not None and not st.session_state.scan_active:
            st.session_state.kinetic_results = None
            st.session_state.inspected_fragment_id = None
            st.session_state.scan_active = True
            st.session_state.scan_last_sent_idx = 0
            
            worker = ScanBackgroundWorker(
                video_path=video_path,
                center=center,
                radius=radius,
                scale=scale,
                baseline_sec=baseline_sec,
                sample_rate=scan_sample_rate,
                threshold_sigma=noise_threshold_sens,
                max_shock_delta=max_shock_delta,
                min_area_mm2=min_area_mm2,
                chrominance_offset=chrominance_offset,
                dish_margin_pct=dish_margin_pct,
                quick_scan=quick_scan,
                parent_gel=parent_gel,
                baseline_frame=baseline_frame
            )
            thread = threading.Thread(target=worker.run, daemon=True)
            thread.start()
            st.session_state.scan_context = {
                'worker': worker,
                'thread': thread
            }
            st.rerun()

        if st.session_state.scan_active and st.session_state.scan_context is not None:
            worker: ScanBackgroundWorker = st.session_state.scan_context['worker']

            @st.fragment(run_every=0.35)
            def render_active_scan_stream():
                with worker.lock:
                    is_fin = worker.is_finished
                    is_p = worker.is_paused
                    prog = worker.progress
                    t_sec = worker.curr_time
                    delta = worker.curr_delta
                    thresh = worker.curr_threshold
                    events = list(worker.events_found)
                    curr_f = worker.curr_frame
                    tot_f = worker.total_frames
                    dur = worker.total_duration
                    time_data = list(worker.time_data)
                    delta_data = list(worker.delta_data)
                    thresh_data = list(worker.thresh_data)
                    fps_p = worker.fps_proc
                    eta = worker.eta
                    start_wall = worker.start_wall_time
                    paused_wall = worker.paused_duration_total
                    results = worker.final_results
                    in_calib = worker.calibration_phase
                    flicker_summary = worker.flicker_summary

                if is_fin and results is not None:
                    st.session_state.kinetic_results = results
                    st.session_state.scan_active = False
                    st.session_state.scan_context = None
                    if results['tracker'].tree.nodes:
                        st.session_state.inspected_fragment_id = list(results['tracker'].tree.nodes.keys())[0]
                    st.rerun(scope="app")
                    return

                # Inline Header: Title on the left, Pause/Resume, Stop, and Live CSV Export on the right
                col_head, col_p, col_s, col_dl = st.columns([3.2, 0.9, 0.9, 1.4], vertical_alignment="center")
                with col_head:
                    st.subheader("Step 3: Streaming Kinetic Analysis", anchor=False)

                pause_label = "Resume" if is_p else "Pause"
                pause_icon = ":material/play_arrow:" if is_p else ":material/pause:"

                with col_p:
                    if st.button(pause_label, icon=pause_icon, key="btn_worker_pause_ctl", use_container_width=True):
                        worker.toggle_pause()
                        st.rerun(scope="fragment")

                with col_s:
                    if st.button("Stop", icon=":material/stop:", key="btn_worker_stop_ctl", type="secondary", use_container_width=True):
                        worker.request_stop()
                        st.rerun(scope="fragment")

                with col_dl:
                    # Live snapshot export of frame data collected so far
                    if time_data:
                        live_rows = []
                        ev_set_live = set(events)
                        for i in range(len(time_data)):
                            t_v = time_data[i]
                            d_c = delta_data[i]
                            d_r = worker.delta_raw_data[i] if i < len(worker.delta_raw_data) else d_c
                            th_v = thresh_data[i] if i < len(thresh_data) else thresh
                            f_i = worker.frame_indices[i] if i < len(worker.frame_indices) else i
                            is_ev = 1 if any(abs(t_v - et) < 0.25 for et in ev_set_live) else 0
                            live_rows.append({
                                'time_sec': round(t_v, 3),
                                'frame_index': f_i,
                                'delta_raw': round(d_r, 4),
                                'delta_corrected': round(d_c, 4),
                                'noise_floor_threshold': round(th_v, 4),
                                'is_confirmed_rupture': is_ev
                            })
                        df_live_csv = pd.DataFrame(live_rows)
                        live_csv_bytes = df_live_csv.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Frame Data (.csv)",
                            icon=":material/download:",
                            data=live_csv_bytes,
                            file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_live_frames.csv",
                            mime="text/csv",
                            key="btn_live_frame_csv",
                            use_container_width=True
                        )

                # Phase 1: Flicker calibration status
                if in_calib:
                    st.info("**Phase 1:** Measuring light and camera oscillations from water-only reference annulus...")
                    st.progress(0.0)
                    return

                # Flicker calibration result banner (shown after calibration finishes)
                if flicker_summary:
                    freq = flicker_summary.get('dominant_freq_hz', 0.0)
                    beta = flicker_summary.get('beta_common_mode', 0.0)
                    rms = flicker_summary.get('rms_amplitude', 0.0)
                    n_px = flicker_summary.get('reference_pixel_count', 0)
                    if freq > 0.5:
                        st.caption(
                            f"Flicker calibration: dominant oscillation {freq:.2f} Hz | "
                            f"RMS amplitude {rms:.2f} | "
                            f"Common-mode coupling β = {beta:.4f} | "
                            f"Reference pixels: {n_px:,}"
                        )
                    else:
                        st.caption("Flicker calibration: no dominant periodic component detected — raw signal used.")

                # Clean single-line noise floor banner
                st.info(f"**Adaptive Noise Floor:** {thresh:.2f} Δ | **Shock Ceiling:** {max_shock_delta:.1f} Δ")

                # Progress bar row: Bar on left, Percentage & Rupture Count in bar color on right
                col_bar, col_stats = st.columns([4.2, 1.2], vertical_alignment="center")
                with col_bar:
                    st.progress(prog)
                with col_stats:
                    pct_val = prog * 100.0
                    n_ev = len(events)
                    # Styled in brand violet (#7030A0) matching progress accent
                    st.markdown(
                        f"<div style='font-size:14px; font-weight:600; color:#7030A0; white-space:nowrap; text-align:right;'>"
                        f"{pct_val:.1f}% &nbsp;•&nbsp; {n_ev} rupture{'s' if n_ev != 1 else ''}"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                if is_p:
                    st.warning("Analysis Paused by User. Press Resume to continue scanning.")
                else:
                    now = time.time()
                    elapsed_wall = max(0.0, now - start_wall - paused_wall) if start_wall > 0 else 0.0
                    st.markdown(
                        f"**Scanning:** {t_sec:.1f}s / {dur:.1f}s &nbsp;•&nbsp; "
                        f"**Frames:** {curr_f:,} / {tot_f:,} &nbsp;•&nbsp; "
                        f"**Elapsed:** {format_eta_timer(elapsed_wall)} &nbsp;•&nbsp; "
                        f"**ETA:** {format_eta_timer(eta)} &nbsp;•&nbsp; "
                        f"**Speed:** ~{fps_p:.0f} fps &nbsp;•&nbsp; "
                        f"**Delta:** {delta:.2f}"
                    )

                # Zero-Flash Streaming Live Kinetic Chart (Option 1: Custom Component via Plotly.extendTraces)
                # (Legacy native Plotly implementation preserved in gelvision/legacy/app_builtin_live_chart.py)
                if time_data:
                    last_idx = st.session_state.get('scan_last_sent_idx', 0)
                    new_times = time_data[last_idx:]
                    new_deltas = delta_data[last_idx:]
                    new_threshs = thresh_data[last_idx:]
                    st.session_state.scan_last_sent_idx = len(time_data)

                    x_start = baseline_sec
                    x_end = max(x_start + 12.0, time_data[-1] + 2.0)
                    all_vals = delta_data + thresh_data
                    y_low = max(0.0, float(min(all_vals)) - 0.25)
                    y_high = max(y_low + 1.2, float(max(all_vals)) + 0.35)

                    live_kinetic_chart(
                        baseline_sec=x_start,
                        x_end=x_end,
                        y_low=y_low,
                        y_high=y_high,
                        new_times=new_times,
                        new_deltas=new_deltas,
                        new_threshs=new_threshs,
                        reset=False,
                        key="live_kinetic_chart_stream"
                    )

            render_active_scan_stream()

        # ==========================================
        # PERSISTENT RESULTS VIEW (Interactive Mindmap & Inspector)
        # ==========================================
        if st.session_state.kinetic_results is not None:
            res = st.session_state.kinetic_results
            time_array = res['time_array']
            diff_array = res['diff_array']
            threshold = res['threshold']
            max_thresh = res.get('max_threshold', 35.0)
            final_events = res['final_events']
            candidate_events = res.get('candidate_events', [])
            area_time = res.get('area_time', [])
            area_data = res.get('area_data', [])
            t_first = res['t_first']
            total_duration = res['total_duration']
            tracker = res['tracker']
            event_cards = res['event_cards']
            center = res['center']
            radius = res['radius']
            scale = res['scale']
            parent_gel = res['parent_gel']

            st.divider()
            st.subheader("Step 3: Kinetics & Swelling Dynamics", anchor=False)
            
            tab_diff, tab_swelling = st.tabs(["Optical Rupture Kinetics (Δ)", "Gel Swelling & Uncurling Kinetics (A)"])
            
            with tab_diff:
                fig_kin = go.Figure()
                fig_kin.add_trace(go.Scatter(
                    x=time_array,
                    y=diff_array,
                    mode='lines',
                    name='Frame Difference (Δ)',
                    line=dict(color='#7030A0', width=2),
                    hovertemplate="Time: %{x:.2f} s<br>Delta: %{y:.2f}<extra></extra>"
                ))
                fig_kin.add_hline(
                    y=threshold,
                    line_dash="dash",
                    line_color="#DC2626",
                    annotation_text=f"Noise Floor ({threshold:.2f})",
                    annotation_position="top left",
                    annotation_font_color="#DC2626"
                )
                fig_kin.add_hline(
                    y=max_thresh,
                    line_dash="dot",
                    line_color="#F59E0B",
                    annotation_text=f"Shock Ceiling ({max_thresh:.1f})",
                    annotation_position="bottom left",
                    annotation_font_color="#F59E0B"
                )
                
                # Tier 1 Confirmed Events (Pink Diamonds)
                if final_events:
                    ev_y = []
                    ev_nums = []
                    for idx, et in enumerate(final_events):
                        closest_idx = min(range(len(time_array)), key=lambda i: abs(time_array[i] - et))
                        ev_y.append(diff_array[closest_idx])
                        ev_nums.append(idx + 1)
                    fig_kin.add_trace(go.Scatter(
                        x=final_events,
                        y=ev_y,
                        mode='markers',
                        name='Confirmed Rupture',
                        marker=dict(symbol='diamond', size=12, color=PINK_HEX, line=dict(width=1.5, color='#7030A0')),
                        customdata=ev_nums,
                        hovertemplate="<b>Rupture #%{customdata}</b><br>Time: %{x:.2f} s<br>Delta: %{y:.2f}<extra></extra>"
                    ))
                    
                # Tier 2 Candidate Micro-Ruptures (Amber Open Diamonds)
                if candidate_events:
                    cand_times = [c['time'] for c in candidate_events]
                    cand_ys = [c['delta'] for c in candidate_events]
                    cand_proms = [c['prominence'] for c in candidate_events]
                    fig_kin.add_trace(go.Scatter(
                        x=cand_times,
                        y=cand_ys,
                        mode='markers',
                        name='Candidate Micro-Rupture',
                        marker=dict(symbol='diamond-open', size=11, color='#F59E0B', line=dict(width=2, color='#F59E0B')),
                        customdata=cand_proms,
                        hovertemplate="<b>Candidate Micro-Rupture</b><br>Time: %{x:.2f} s<br>Delta: %{y:.2f}<br>Prominence: +%{customdata:.2f}<extra></extra>"
                    ))

                y_min = max(0.0, float(np.min(diff_array)) - 0.35) if diff_array else 1.8
                y_max = min(max_thresh, max(4.2, float(np.max(diff_array)) + 0.35)) if diff_array else 4.2

                fig_kin.update_layout(
                    title=dict(text="Hydrogel Rupture Kinetics (Optical Spikes vs Rolling Noise & Disturbance Ceilings)", font=dict(size=15, color="#0F172A")),
                    xaxis=dict(title="Time (s)", showgrid=True, gridcolor="#F1F5F9"),
                    yaxis=dict(
                        title="Delta (Mean Gray-Level Change / px)", 
                        range=[y_min, y_max],
                        showgrid=True, 
                        gridcolor="#F1F5F9"
                    ),
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    hovermode="closest",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=45, r=20, t=50, b=45),
                    height=360
                )
                st.plotly_chart(fig_kin, use_container_width=True, config={"displaylogo": False, "responsive": True})
                
                # High-res export buttons for kinetics figure
                col_exp_png, col_exp_svg, col_exp_spacer = st.columns([1.2, 1.2, 2.6])
                try:
                    fig_dict = fig_kin.to_dict()
                    with col_exp_png:
                        st.download_button(
                            label="Save Kinetics (300 DPI PNG)",
                            data=render_figure_bytes(fig_dict, "png", 1600, 800, scale=3),
                            file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_kinetics_300dpi.png",
                            mime="image/png",
                            icon=":material/image:"
                        )
                    with col_exp_svg:
                        st.download_button(
                            label="Save Kinetics (Vector SVG)",
                            data=render_figure_bytes(fig_dict, "svg", 1200, 600, scale=1),
                            file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_kinetics.svg",
                            mime="image/svg+xml",
                            icon=":material/draw:"
                        )
                except Exception:
                    pass

            with tab_swelling:
                if len(area_time) > 1:
                    fig_area = go.Figure()
                    fig_area.add_trace(go.Scatter(
                        x=area_time,
                        y=area_data,
                        mode='lines+markers',
                        name='Total Gel Area (A)',
                        line=dict(color='#22B14C', width=2.5),
                        marker=dict(size=6, color='#18453B'),
                        hovertemplate="Time: %{x:.1f} s<br>Area: %{y:.2f} mm²<extra></extra>"
                    ))
                    fig_area.update_layout(
                        title=dict(text="Hydrogel Swelling & Uncurling Dynamics (2D Projected Area vs Time)", font=dict(size=15, color="#0F172A")),
                        xaxis=dict(title="Time (s)", showgrid=True, gridcolor="#F1F5F9"),
                        yaxis=dict(title="Total Projected Area (mm²)", showgrid=True, gridcolor="#F1F5F9"),
                        plot_bgcolor="#FFFFFF",
                        paper_bgcolor="#FFFFFF",
                        margin=dict(l=45, r=20, t=50, b=45),
                        height=340
                    )
                    st.plotly_chart(fig_area, use_container_width=True, config={"displaylogo": False, "responsive": True})
                    
                    col_area_png, col_area_svg, _ = st.columns([1.2, 1.2, 2.6])
                    try:
                        fig_area_dict = fig_area.to_dict()
                        with col_area_png:
                            st.download_button(
                                label="Save Swelling Curve (300 DPI PNG)",
                                data=render_figure_bytes(fig_area_dict, "png", 1600, 800, scale=3),
                                file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_swelling_300dpi.png",
                                mime="image/png",
                                icon=":material/image:"
                            )
                        with col_area_svg:
                            st.download_button(
                                label="Save Swelling Curve (Vector SVG)",
                                data=render_figure_bytes(fig_area_dict, "svg", 1200, 600, scale=1),
                                file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_swelling.svg",
                                mime="image/svg+xml",
                                icon=":material/draw:"
                            )
                    except Exception:
                        pass
                else:
                    st.info("Area kinetics requires longer video scans to populate uncurling curves.")

            # Metrics Summary
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Time to First Rupture", f"{t_first:.1f} s" if t_first is not None else "N/A")
            c2.metric("Confirmed Events", len(final_events))
            c3.metric("Candidate Micro-Ruptures", len(candidate_events))
            c4.metric("Active Gel Fragments", len(tracker.tree.get_active_fragments()))

            # --- STEP 4: CANDIDATE MICRO-RUPTURE REVIEW PANEL ---
            if candidate_events:
                st.divider()
                st.subheader("Step 4: Micro-Rupture Candidate Review (Slow-Mo & Scrubbing)", anchor=False)
                st.markdown(
                    "The following subtle optical spikes deviated from baseline fluid oscillations. "
                    "Review the **4.5-second video snippet below (supports 0.25x / 0.5x slo-mo and scrubbing)** "
                    "to confirm whether a micro-crack occurred or dismiss it as fluid ripple."
                )

                cand_labels = [
                    f"Candidate #{idx+1} [{c.get('tier', 'standard').upper()}]: "
                    f"t = {c['time']:.1f}s (Δ = {c['delta']:.2f}, Prominence = +{c['prominence']:.2f}, Local-Z = {c.get('local_z', 0.0):.1f}σ)"
                    for idx, c in enumerate(candidate_events)
                ]
                chosen_cand_idx = st.selectbox("Select Candidate Spike to Investigate:", range(len(candidate_events)), format_func=lambda i: cand_labels[i])
                chosen_cand = candidate_events[chosen_cand_idx]
                cand_t = chosen_cand['time']

                col_player, col_recoil = st.columns([1.2, 1.2])
                with col_player:
                    st.markdown(f"**Playback Snippet:** {cand_t - 1.5:.1f}s to {cand_t + 3.0:.1f}s")
                    with VideoStreamer(video_path) as streamer:
                        clip_data = streamer.extract_clip(max(0.0, cand_t - 1.5), min(total_duration, cand_t + 3.0))
                    if clip_data:
                        st.video(clip_data)
                    else:
                        st.info("Clip preview unavailable.")

                with col_recoil:
                    st.markdown("**Side-by-Side Recoil Inspection:**")
                    with VideoStreamer(video_path) as streamer:
                        f_pre = streamer.get_frame_at_sec(max(0.0, cand_t - 1.0))
                        f_post = streamer.get_frame_at_sec(min(total_duration, cand_t + 2.0))
                    
                    subcol1, subcol2 = st.columns(2)
                    with subcol1:
                        if f_pre is not None:
                            st.image(f_pre, caption=f"Pre-Event (t = {cand_t - 1.0:.1f}s)", use_container_width=True)
                    with subcol2:
                        if f_post is not None:
                            expected_seeds = [node.centroid for node in tracker.tree.get_active_fragments()]
                            cand_frags, _ = segment_fragments(
                                f_post, center, radius, scale,
                                min_area_mm2=min_area_mm2,
                                chrominance_offset=chrominance_offset,
                                max_dish_radius_frac=(dish_margin_pct / 100.0),
                                parent_gel=parent_gel,
                                expected_seeds=expected_seeds
                            )
                            cand_overlay = f_post.copy()
                            for cf in cand_frags:
                                cv2.drawContours(cand_overlay, [cf['contour']], -1, PINK_BGR, 2)
                            st.image(cand_overlay, caption=f"Post-Recoil (t = {cand_t + 2.0:.1f}s)", use_container_width=True)

                col_btn_accept, col_btn_dismiss, _ = st.columns([1.5, 1.5, 3])
                with col_btn_accept:
                    if st.button("Confirm as Rupture Event", icon=":material/check:", type="primary", key="btn_accept_cand"):
                        with VideoStreamer(video_path) as streamer:
                            f_post = streamer.get_frame_at_sec(min(total_duration, cand_t + 2.0))
                        if f_post is not None:
                            expected_seeds = [node.centroid for node in tracker.tree.get_active_fragments()]
                            frags, _ = segment_fragments(
                                f_post, center, radius, scale,
                                min_area_mm2=min_area_mm2,
                                chrominance_offset=chrominance_offset,
                                max_dish_radius_frac=(dish_margin_pct / 100.0),
                                parent_gel=parent_gel,
                                expected_seeds=expected_seeds
                            )
                            fission_res = tracker.process_rupture_event(
                                event_id=len(final_events) + 1,
                                time_sec=cand_t,
                                candidate_fragments=frags,
                                frame_rgb=f_post
                            )
                            ov = f_post.copy()
                            limit_radius = int(radius * (dish_margin_pct / 100.0))
                            cv2.circle(ov, center, limit_radius, (255, 140, 0), 2)
                            for f in frags:
                                cv2.drawContours(ov, [f['contour']], -1, PINK_BGR, 3)
                                cx, cy = int(f['centroid'][0]), int(f['centroid'][1])
                                cv2.putText(ov, f"#{f['id']} ({f['area_mm2']:.1f} mm²)", (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PINK_BGR, 2)
                            
                            parent_lbl = fission_res[0] if fission_res else "None"
                            daughter_lbls = [d.id for d in fission_res[1]] if fission_res else []
                            
                            event_cards.append({
                                'event_id': len(final_events) + 1,
                                'time': cand_t,
                                'overlay': ov,
                                'new_pieces': max(0, len(frags) - len(expected_seeds)),
                                'total_pieces': len(frags),
                                'total_area': sum(f['area_mm2'] for f in frags),
                                'parent_cleaved': parent_lbl,
                                'daughters_created': daughter_lbls
                            })
                            final_events.append(cand_t)
                            final_events.sort()
                            candidate_events.pop(chosen_cand_idx)
                            st.session_state.kinetic_results['final_events'] = final_events
                            st.session_state.kinetic_results['candidate_events'] = candidate_events
                            st.session_state.kinetic_results['event_cards'] = event_cards
                            st.rerun()

                with col_btn_dismiss:
                    if st.button("Dismiss Candidate", icon=":material/close:", key="btn_dismiss_cand"):
                        candidate_events.pop(chosen_cand_idx)
                        st.session_state.kinetic_results['candidate_events'] = candidate_events
                        st.rerun()

            # --- STEP 5: INTERACTIVE LINEAGE MINDMAP & SPECIMEN INSPECTOR ---
            st.divider()
            st.subheader("Step 5: Hydrogel Rupture Mindmap & Fragment Inspector", anchor=False)
            st.markdown(
                "Track the cleavage lineage of the hydrogel like a nuclear decay chain. "
                "**Click any node on the Mindmap below** (or choose from the selector) to inspect that individual piece."
            )

            @st.fragment
            def render_mindmap_and_inspector(video_path: str):
                # Standardized Color Key Banner across Mindmap & Hierarchy Diagram
                st.markdown(
                    "<div style='display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-bottom:12px; font-size:13px; font-weight:500;'>"
                    "<span style='display:inline-flex; align-items:center; gap:6px;'><span style='width:12px; height:12px; border-radius:50%; background-color:#FD0FFD; display:inline-block;'></span>Parent Gel (Gen 0)</span>"
                    "<span style='display:inline-flex; align-items:center; gap:6px;'><span style='width:12px; height:12px; border-radius:50%; background-color:#22B14C; display:inline-block;'></span>Intact Fragment (Terminal)</span>"
                    "<span style='display:inline-flex; align-items:center; gap:6px;'><span style='width:12px; height:12px; border-radius:50%; background-color:#7030A0; display:inline-block;'></span>Cleaved Precursor</span>"
                    "<span style='display:inline-flex; align-items:center; gap:6px;'><span style='width:12px; height:12px; border-radius:50%; border:2.5px solid #D97706; background-color:#FEF08A; display:inline-block;'></span>Selected Specimen</span>"
                    "</div>",
                    unsafe_allow_html=True
                )

                tab_plotly, tab_dot = st.tabs(["Interactive Mindmap", "Lineage Hierarchy Diagram"])
                
                with tab_plotly:
                    current_node_id = st.session_state.get('inspected_fragment_id', None)
                    mindmap_fig = tracker.tree.build_plotly_mindmap(highlighted_id=current_node_id)
                    select_event = st.plotly_chart(
                        mindmap_fig,
                        on_select="rerun",
                        selection_mode=["points"],
                        key="mindmap_plotly",
                        use_container_width=True,
                        config={"displaylogo": False, "responsive": True}
                    )
                    
                    col_map_png, col_map_svg, _ = st.columns([1.1, 1.1, 2.8])
                    try:
                        map_dict = mindmap_fig.to_dict()
                        with col_map_png:
                            st.download_button(
                                label="Save Mindmap (300 DPI PNG)",
                                data=render_figure_bytes(map_dict, "png", 1600, 900, scale=3),
                                file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_mindmap_300dpi.png",
                                mime="image/png",
                                icon=":material/image:"
                            )
                        with col_map_svg:
                            st.download_button(
                                label="Save Mindmap (Vector SVG)",
                                data=render_figure_bytes(map_dict, "svg", 1300, 750, scale=1),
                                file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_mindmap.svg",
                                mime="image/svg+xml",
                                icon=":material/draw:"
                            )
                    except Exception:
                        pass
                    
                    if select_event and "selection" in select_event and "points" in select_event["selection"]:
                        pts = select_event["selection"]["points"]
                        if len(pts) > 0 and "customdata" in pts[0]:
                            clicked_custom = pts[0]["customdata"]
                            if clicked_custom in tracker.tree.nodes:
                                if st.session_state.inspected_fragment_id != clicked_custom:
                                    st.session_state.inspected_fragment_id = clicked_custom
                                    st.rerun(scope="fragment")

                with tab_dot:
                    current_node_id = st.session_state.get('inspected_fragment_id', None)
                    dot_source = tracker.tree.build_dot_graph(highlighted_id=current_node_id)
                    st.graphviz_chart(dot_source, use_container_width=True)

                st.divider()
                st.markdown("#### Individual Fragment Inspector")

                all_ids = list(tracker.tree.nodes.keys())
                current_sel = st.session_state.inspected_fragment_id
                if current_sel not in all_ids:
                    current_sel = all_ids[0] if all_ids else None
                    st.session_state.inspected_fragment_id = current_sel

                if all_ids:
                    col_insp_ctrl, col_insp_preview, col_insp_meta = st.columns([1.1, 1.2, 1.7])
                    
                    with col_insp_ctrl:
                        def on_select_node_change():
                            st.session_state.inspected_fragment_id = st.session_state.node_picker_sel

                        current_index = all_ids.index(current_sel) if current_sel in all_ids else 0
                        st.selectbox(
                            "Selected Specimen / Fragment ID",
                            options=all_ids,
                            index=current_index,
                            key="node_picker_sel",
                            on_change=on_select_node_change
                        )

                        if current_sel and current_sel in tracker.tree.nodes:
                            node = tracker.tree.nodes[current_sel]
                            if node.generation == 0:
                                badge_html = '<span class="lineage-badge badge-parent">Parent Gel (Gen 0)</span>'
                            elif node.is_active:
                                badge_html = f'<span class="lineage-badge badge-active">Terminal Fragment (Gen {node.generation})</span>'
                            else:
                                badge_html = f'<span class="lineage-badge badge-cleaved">Cleaved Precursor (Gen {node.generation})</span>'
                            st.markdown(badge_html, unsafe_allow_html=True)

                    with col_insp_preview:
                        if current_sel and current_sel in tracker.tree.nodes:
                            node = tracker.tree.nodes[current_sel]
                            if node.thumbnail is not None:
                                st.image(
                                    node.thumbnail,
                                    caption=f"Specimen #{node.id} Isolated Optical View",
                                    use_container_width=True
                                )

                    with col_insp_meta:
                        if current_sel and current_sel in tracker.tree.nodes:
                            node = tracker.tree.nodes[current_sel]
                            path_ids = tracker.tree.get_lineage_path(node.id)
                            path_str = " → ".join([f"#{pid}" for pid in path_ids])
                            st.markdown(f"**Lineage Path:** `{path_str}`")

                            mcol1, mcol2 = st.columns(2)
                            mcol1.metric("Area (mm²)", f"{node.area_mm2:.2f}")
                            mcol2.metric("Area (px)", f"{node.area_px:,}")

                            mcol3, mcol4 = st.columns(2)
                            mcol3.metric("Birth Time", f"{node.birth_time:.1f} s")
                            mcol4.metric("Circularity", f"{node.circularity:.3f}")

                            if not node.is_active and node.death_time is not None:
                                st.info(f"Cleaved at **{node.death_time:.1f}s** into {len(node.children)} daughter pieces: `{', '.join(node.children)}`")
                            else:
                                st.success("Intact piece (persisted to end of video without further rupture).")
                else:
                    st.info("No fragments tracked yet.")

            render_mindmap_and_inspector(video_path)

            # --- STEP 6: RUPTURE EVENT HIGHLIGHT REEL WITH DELETE CONTROLS ---
            if event_cards:
                st.divider()
                st.subheader("Step 6: Rupture Event Frames", anchor=False)

                @st.fragment
                def render_event_cards_reel():
                    cols = st.columns(min(3, len(event_cards)))
                    for idx, ec in enumerate(event_cards):
                        with cols[idx % len(cols)]:
                            cleaved_info = f"Specimen #{ec['parent_cleaved']} cleaved" if ec['parent_cleaved'] != 'None' else "Initial Cleavage"
                            st.image(
                                ec['overlay'],
                                caption=f"Event #{ec['event_id']} ({ec['time']:.1f}s): {cleaved_info} → {ec['new_pieces']} daughter piece(s) (Total: {ec['total_pieces']})",
                                use_container_width=True
                            )
                            
                            # Delete Event Popover with exact specified "Delete Event #x? 'Yes' and 'No'"
                            with st.popover(f"Delete Event #{ec['event_id']}", icon=":material/delete:"):
                                st.markdown(f"**Delete Event #{ec['event_id']}?**")
                                col_y, col_n = st.columns(2)
                                with col_y:
                                    if st.button("Yes", key=f"del_yes_{ec['event_id']}", type="primary", use_container_width=True):
                                        tracker.delete_event(ec['event_id'])
                                        if ec['time'] in final_events:
                                            final_events.remove(ec['time'])
                                        new_cards = [c for c in event_cards if c['event_id'] != ec['event_id']]
                                        st.session_state.kinetic_results['final_events'] = final_events
                                        st.session_state.kinetic_results['event_cards'] = new_cards
                                        if tracker.tree.nodes:
                                            st.session_state.inspected_fragment_id = list(tracker.tree.nodes.keys())[0]
                                        st.rerun()
                                with col_n:
                                    st.button("No", key=f"del_no_{ec['event_id']}", use_container_width=True)

                render_event_cards_reel()

            # --- STEP 7: EXCEL REPORT EXPORT ---
            st.divider()
            st.subheader("Step 7: Quantitative Export", anchor=False)
            
            df_lineage = tracker.tree.to_dataframe()
            df_events = tracker.tree.events_dataframe()
            
            if not df_lineage.empty and 'status' in df_lineage.columns:
                df_active = df_lineage[df_lineage['status'].str.contains('Active|Intact', case=False, na=False)]
            else:
                df_active = pd.DataFrame(columns=df_lineage.columns)

            st.dataframe(df_lineage, use_container_width=True)

            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df_lineage.to_excel(writer, index=False, sheet_name='Lineage Family Tree')
                if not df_events.empty:
                    df_events.to_excel(writer, index=False, sheet_name='Rupture Events')
                if not df_active.empty:
                    df_active.to_excel(writer, index=False, sheet_name='Final Pieces Census')
                
                # Metadata & Flicker Calibration Summary Sheet
                flicker_meta = res.get('flicker_summary', {})
                meta_rows = [
                    {'Parameter': 'Video Filename', 'Value': os.path.basename(video_path)},
                    {'Parameter': 'Total Duration (s)', 'Value': round(res.get('total_duration', 0.0), 2)},
                    {'Parameter': 'Time to First Rupture (s)', 'Value': round(res.get('t_first', 0.0), 2) if res.get('t_first') else 'None'},
                    {'Parameter': 'Confirmed Ruptures Found', 'Value': len(res.get('final_events', []))},
                    {'Parameter': 'Candidate Events Flagged', 'Value': len(res.get('candidate_events', []))},
                    {'Parameter': 'Scale (px/mm)', 'Value': round(res.get('scale', 0.0), 2)},
                    {'Parameter': 'Dish Radius (px)', 'Value': res.get('radius', 0)},
                    {'Parameter': 'Initial Parent Area (mm²)', 'Value': round(res.get('parent_gel', {}).get('area_mm2', 0.0), 2)},
                    {'Parameter': 'Flicker Dominant Frequency (Hz)', 'Value': flicker_meta.get('dominant_freq_hz', 'N/A')},
                    {'Parameter': 'Flicker RMS Amplitude', 'Value': flicker_meta.get('rms_amplitude', 'N/A')},
                    {'Parameter': 'Common-Mode Coupling (Beta)', 'Value': flicker_meta.get('beta_common_mode', 'N/A')},
                    {'Parameter': 'Reference Pixel Count', 'Value': flicker_meta.get('reference_pixel_count', 'N/A')},
                    {'Parameter': 'Calibrated Noise Floor Sigma', 'Value': flicker_meta.get('noise_floor_sigma', 'N/A')}
                ]
                df_meta = pd.DataFrame(meta_rows)
                df_meta.to_excel(writer, index=False, sheet_name='Metadata & Calibration')

            col_dl_xlsx, col_dl_csv = st.columns([1.2, 1.2])
            with col_dl_xlsx:
                st.download_button(
                    label="Download Table (.xlsx)",
                    icon=":material/download:",
                    data=output.getvalue(),
                    file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_lineage_analysis.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True
                )
            
            with col_dl_csv:
                # Build comprehensive diagnostic raw kinetics CSV
                times_arr = res.get('time_array', [])
                deltas_arr = res.get('diff_array', [])
                deltas_raw = res.get('diff_array_raw', deltas_arr)
                thresh_arr = res.get('threshold_array', [res.get('threshold', 2.8)] * len(times_arr))
                f_indices = res.get('frame_indices', list(range(len(times_arr))))

                ev_set = set(res.get('final_events', []))
                cand_map = {c['time']: c for c in res.get('candidate_events', [])}

                csv_rows = []
                for i in range(len(times_arr)):
                    t_val = times_arr[i]
                    d_corr = deltas_arr[i] if i < len(deltas_arr) else np.nan
                    d_raw = deltas_raw[i] if i < len(deltas_raw) else d_corr
                    th_val = thresh_arr[i] if i < len(thresh_arr) else res.get('threshold', 2.8)
                    f_idx = f_indices[i] if i < len(f_indices) else ""
                    
                    is_conf = 1 if any(abs(t_val - ev_t) < 0.25 for ev_t in ev_set) else 0
                    is_cand = 1 if any(abs(t_val - ct) < 0.25 for ct in cand_map.keys()) else 0
                    c_info = next((c for ct, c in cand_map.items() if abs(t_val - ct) < 0.25), None)
                    c_tier = c_info.get('tier', "") if c_info else ""
                    c_prom = c_info.get('prominence', "") if c_info else ""
                    c_z = c_info.get('local_z', "") if c_info else ""

                    csv_rows.append({
                        'time_sec': round(t_val, 3),
                        'frame_index': f_idx,
                        'delta_raw': round(d_raw, 4),
                        'delta_corrected': round(d_corr, 4),
                        'noise_floor_threshold': round(th_val, 4),
                        'is_confirmed_rupture': is_conf,
                        'is_candidate': is_cand,
                        'candidate_tier': c_tier,
                        'candidate_prominence': round(c_prom, 4) if isinstance(c_prom, float) else c_prom,
                        'candidate_local_z': c_z
                    })
                
                df_scan_csv = pd.DataFrame(csv_rows)
                csv_bytes = df_scan_csv.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Raw Data (.csv)",
                    icon=":material/table_view:",
                    data=csv_bytes,
                    file_name=f"{os.path.splitext(os.path.basename(video_path))[0]}_kinetics_raw.csv",
                    mime="text/csv",
                    use_container_width=True
                )

# ==========================================
# MODULE 2: RUPTURE (IMAGE)
# ==========================================
elif assay_type == "Rupture (Image)":
    st.subheader("Step 1: Load Image", anchor=False)
    uploaded_file = st.file_uploader("Upload a hydrogel micrograph or final frame (.png, .tif, .jpg)", type=["png", "tif", "jpg", "jpeg"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        st.subheader("Step 2: Dish Detection & Segmentation", anchor=False)
        with st.spinner("Detecting dish boundary and calibrating scale..."):
            center, radius, scale = detect_dish(image_rgb)
            center = (int(center[0]), int(center[1]))
            
        st.info(f"Detected Pyrex Dish: Center = {center}, Radius = {radius} px | Calibration = {scale:.2f} px/mm")
        
        with st.spinner("Segmenting hydrogel fragments..."):
            parent_gel = detect_parent_gel(
                image_rgb, center, radius, scale,
                chrominance_offset=chrominance_offset,
                max_dish_radius_frac=(dish_margin_pct / 100.0)
            )
            fragments, mask = segment_fragments(
                image_rgb, center, radius, scale,
                min_area_mm2=min_area_mm2,
                chrominance_offset=chrominance_offset,
                max_dish_radius_frac=(dish_margin_pct / 100.0),
                parent_gel=parent_gel
            )
            
        overlay = image_rgb.copy()
        limit_radius = int(radius * (dish_margin_pct / 100.0))
        cv2.circle(overlay, center, limit_radius, (255, 140, 0), 2)
        for f in fragments:
            cv2.drawContours(overlay, [f['contour']], -1, PINK_BGR, 3)
            cx, cy = int(f['centroid'][0]), int(f['centroid'][1])
            label = f"#{f['id']} ({f['area_mm2']:.1f} mm²)"
            cv2.putText(overlay, label, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PINK_BGR, 2)
            
        blended = cv2.addWeighted(image_rgb, 0.65, overlay, 0.35, 0)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image_rgb, caption="Raw Frame", use_container_width=True)
        with col2:
            st.image(blended, caption="Segmented Fragments (Pink Outlines)", use_container_width=True)
            
        st.subheader("Step 3: Quantitative Results & Fragment Inspector", anchor=False)
        total_area_mm2 = sum(f['area_mm2'] for f in fragments)
        
        c1, c2 = st.columns(2)
        c1.metric("Confirmed Hydrogel Pieces", len(fragments))
        c2.metric("Total Specimen Area", f"{total_area_mm2:.2f} mm²")
        
        if fragments:
            col_list, col_inspect = st.columns([1.2, 1.0])
            with col_list:
                df = pd.DataFrame([{
                    'Piece ID': f"#{f['id']}",
                    'Area (mm²)': round(f['area_mm2'], 2),
                    'Area (px)': f['area_px'],
                    'Circularity': round(f['circularity'], 3)
                } for f in fragments])
                st.dataframe(df, use_container_width=True)
            
            with col_inspect:
                frag_opts = [f"Piece #{f['id']}" for f in fragments]
                sel_f_str = st.selectbox("Inspect Individual Gel Piece:", frag_opts)
                sel_f_idx = frag_opts.index(sel_f_str)
                selected_f = fragments[sel_f_idx]
                
                thumb = extract_thumbnail(
                    image_rgb,
                    selected_f['contour'],
                    selected_f['bbox'],
                    outline_color=PINK_BGR,
                    thickness=2
                )
                st.image(thumb, caption=f"Piece #{selected_f['id']} Isolated View", use_container_width=True)
                
                ic1, ic2 = st.columns(2)
                ic1.metric("Area (mm²)", f"{selected_f['area_mm2']:.2f}")
                ic2.metric("Circularity", f"{selected_f['circularity']:.3f}")

            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Fragment Data')
            
            st.download_button(
                label="Download Excel Report",
                icon=":material/download:",
                data=output.getvalue(),
                file_name="rupture_image_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
