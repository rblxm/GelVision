import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict, Any
from scipy.signal import find_peaks
from gelvision.core.video_streamer import VideoStreamer
from gelvision.core.flicker_calibrator import FlickerModel

def find_stable_baseline_frame(
    video_path: str,
    center: Tuple[int, int],
    radius: int,
    search_seconds: float = 25.0,
    sample_rate: float = 2.0,
    shock_delta_threshold: float = 15.0
) -> Tuple[float, np.ndarray]:
    """
    Scans the beginning of the video to find the moment the dish becomes calm
    (e.g., after the spatula is withdrawn and the liquid settles).
    Uses high-speed downsampled ROI to run at 200+ fps.
    """
    cx, cy = center
    roi_size = 512
    Y5, X5 = np.ogrid[:roi_size, :roi_size]
    mask_512 = ((X5 - (roi_size // 2))**2 + (Y5 - (roi_size // 2))**2 < ((roi_size // 2) * 0.90)**2).astype(np.uint8)
    dish_pixel_count = max(1, int(np.count_nonzero(mask_512)))
    
    prev_gray_roi = None
    last_shock_time = 0.0
    settled_time = 0.0
    consecutive_calm = 0

    with VideoStreamer(video_path) as streamer:
        img_w, img_h = streamer.width, streamer.height
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(img_w, cx + radius)
        y2 = min(img_h, cy + radius)
        
        for t, gray_frame in streamer.coarse_scan(sample_rate=sample_rate, as_gray=True, use_grab=True):
            if t > search_seconds:
                break
                
            dish_roi = gray_frame[y1:y2, x1:x2]
            small_gray = cv2.resize(dish_roi, (roi_size, roi_size), interpolation=cv2.INTER_NEAREST) * mask_512
            
            if prev_gray_roi is not None:
                diff = cv2.absdiff(small_gray, prev_gray_roi)
                delta = float(np.sum(diff) / dish_pixel_count)
                
                if delta > shock_delta_threshold:
                    last_shock_time = t
                    consecutive_calm = 0
                else:
                    consecutive_calm += 1
                    if consecutive_calm >= 4 and t > (last_shock_time + 1.0):
                        settled_time = t
                        # Retrieve full resolution RGB frame at settled time
                        settled_rgb = streamer.get_frame_at_sec(settled_time)
                        return settled_time, settled_rgb

            prev_gray_roi = small_gray
            settled_time = t

        settled_rgb = streamer.get_frame_at_sec(settled_time)
        return settled_time, settled_rgb


def detect_rupture_events(
    video_path: str,
    center: Tuple[int, int],
    radius: int,
    start_time: float = 0.0,
    sample_rate: float = 1.0,
    threshold_sigma: float = 1.75,
    max_delta_threshold: float = 35.0,
    rolling_window_sec: float = 60.0,
    use_grab: bool = True,
    flicker_model: Optional[FlickerModel] = None
):
    """
    High-performance kinetic event detector with optional common-mode flicker removal.

    SIGNAL PIPELINE (when flicker_model is provided)
    -------------------------------------------------
    1. Compute raw dish frame delta δ_raw(t).
    2. Apply common-mode correction:
           δ(t) = δ_raw(t) - β · r(t)
       where β is fitted during flicker calibration and r(t) is the
       normalised reference-annulus brightness at the nearest calibration frame.
    3. Update the MAD rolling baseline using corrected δ values only.
       Samples above the dynamic threshold are excluded once the threshold
       is locked, preventing post-rupture contamination.
    4. Rupture event detection on corrected δ.

    Without a flicker_model, the pipeline runs as before (raw δ only).

    THRESHOLD ALGORITHM
    -------------------
    Rolling window of quiet-state corrected deltas (60 s × sample_rate samples).
    Noise floor = median(window) + clamp(σ · 1.4826 · MAD(window), 0.20, 1.0)
    where σ = threshold_sigma (default 1.75).

    REFRACTORY RULE
    ---------------
    After a confirmed event the threshold is held constant for a refractory
    period (5 × sample_interval seconds). The window does not update during
    refractory, preventing the genuine step-shift in gel brightness from
    inflating the threshold.
    """
    time_array = []
    diff_array = []
    corrected_array = []
    event_timestamps = []
    
    cx, cy = center
    roi_size = 512
    Y5, X5 = np.ogrid[:roi_size, :roi_size]
    mask_512 = ((X5 - (roi_size // 2))**2 + (Y5 - (roi_size // 2))**2 < ((roi_size // 2) * 0.90)**2).astype(np.uint8)
    dish_pixel_count = max(1, int(np.count_nonzero(mask_512)))
    
    prev_gray_roi = None
    in_event = False
    refractory_until = -1.0
    
    rolling_deltas = []
    rolling_max_len = max(10, int(rolling_window_sec * sample_rate))
    
    # Seed the dynamic threshold from calibration noise floor if available
    seed_sigma = flicker_model.noise_floor_sigma if flicker_model else 0.0
    dynamic_threshold = max(2.5, seed_sigma * 2.5) if seed_sigma > 0 else 2.5
    threshold_locked = False
    was_locked = False
    refractory_hold_sec = max(3.0, 5.0 / sample_rate)

    with VideoStreamer(video_path) as streamer:
        total_frames = streamer.frame_count
        fps = streamer.fps
        img_w, img_h = streamer.width, streamer.height
        
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(img_w, cx + radius)
        y2 = min(img_h, cy + radius)
        
        for t, gray_frame in streamer.coarse_scan(sample_rate=sample_rate, start_sec=start_time, as_gray=True, use_grab=use_grab):
            curr_frame_idx = min(total_frames, int(t * fps))
            
            dish_roi = gray_frame[y1:y2, x1:x2]
            small_gray = cv2.resize(dish_roi, (roi_size, roi_size), interpolation=cv2.INTER_NEAREST) * mask_512
            
            # The very first frame establishes the baseline; do not yield or record delta=0.0
            if prev_gray_roi is None:
                prev_gray_roi = small_gray
                continue

            diff = cv2.absdiff(small_gray, prev_gray_roi)
            delta_raw = float(np.sum(diff) / dish_pixel_count)

            # Common-mode flicker removal
            delta = flicker_model.remove_common_mode(delta_raw, t) if flicker_model else delta_raw

            time_array.append(t)
            diff_array.append(delta_raw)
            corrected_array.append(delta)
            
            is_shock = False
            just_locked = False
            in_refractory = (t < refractory_until)
            
            # Check for external shock (spatula/camera bump)
            if delta_raw > max_delta_threshold:
                is_shock = True

            # Rolling baseline with refractory hold
            if not is_shock and not in_refractory:
                if not threshold_locked or delta <= dynamic_threshold:
                    rolling_deltas.append(delta)
                    if len(rolling_deltas) > rolling_max_len:
                        rolling_deltas.pop(0)
                    
                if len(rolling_deltas) > 0:
                    win_np = np.array(rolling_deltas)
                    bg_median = float(np.median(win_np))
                    bg_mad = float(np.median(np.abs(win_np - bg_median)))
                    # Normalized MAD (σ-consistent for Gaussian noise)
                    norm_mad = max(bg_mad * 1.4826, 0.06)
                    # Spread: threshold_sigma · norm_mad, clamped [0.20, 1.0] Δ
                    spread = min(max(threshold_sigma * norm_mad, 0.20), 1.0)
                    dynamic_threshold = bg_median + spread
                
                if not threshold_locked and len(rolling_deltas) >= int(5 * sample_rate):
                    threshold_locked = True
                    if not was_locked:
                        just_locked = True
                        was_locked = True
            
            # Rupture event detection on corrected signal
            if delta > dynamic_threshold and delta <= max_delta_threshold and not in_refractory:
                if not in_event:
                    event_timestamps.append(t)
                    in_event = True
                    refractory_until = t + refractory_hold_sec
            else:
                in_event = False

            prev_gray_roi = small_gray
            
            yield {
                'is_complete': False,
                'progress': t / streamer.duration if streamer.duration > 0 else 0,
                'time': t,
                'current_frame': curr_frame_idx,
                'total_frames': total_frames,
                'delta': delta,
                'delta_raw': delta_raw,
                'is_shock': is_shock,
                'events_found': event_timestamps.copy(),
                'threshold': dynamic_threshold,
                'threshold_locked': threshold_locked,
                'just_locked': just_locked,
                'max_threshold': max_delta_threshold
            }

    t_first = event_timestamps[0] if event_timestamps else None
    
    # Robust candidate search (MAD-scaled cutoffs)
    signal_for_peaks = np.array(corrected_array) if corrected_array else np.array(diff_array)
    time_np = np.array(time_array)

    candidate_events: List[Dict[str, Any]] = []
    if len(signal_for_peaks) >= 10:
        med_sig = float(np.median(signal_for_peaks))
        mad_sig = float(np.median(np.abs(signal_for_peaks - med_sig)))
        sigma_noise = max(mad_sig * 1.4826, 0.05)
        
        # High-confidence global floor: median + 1.25 * sigma_noise
        cand_floor = med_sig + (1.25 * sigma_noise)
        # Prominence scaled by robust noise level: at least 1.8 * sigma_noise
        min_prom = max(1.8 * sigma_noise, 0.22)
        # Minimum peak separation: at least 4.0 seconds
        min_dist = max(2, int(4.0 * sample_rate))

        peaks, props = find_peaks(
            signal_for_peaks, 
            height=cand_floor,
            prominence=min_prom, 
            distance=min_dist
        )
        
        # Local window for neighborhood z-score (25 samples ≈ 25s window)
        w_half = 12
        for idx, p in enumerate(peaks):
            pt = float(time_np[p])
            p_val = float(signal_for_peaks[p])
            if any(abs(pt - et) < 3.0 for et in event_timestamps):
                continue
            if p_val > max_delta_threshold:
                continue
            
            # Local background MAD in neighborhood around the peak
            w_start = max(0, p - w_half)
            w_end = min(len(signal_for_peaks), p + w_half + 1)
            local_win = signal_for_peaks[w_start:w_end]
            loc_med = float(np.median(local_win))
            loc_mad = float(np.median(np.abs(local_win - loc_med)))
            loc_sigma = max(loc_mad * 1.4826, 0.04)
            local_z = (p_val - loc_med) / loc_sigma

            prom = float(props['prominences'][idx])
            
            # Only include if peak distinctly rises above its local oscillation envelope
            if local_z >= 2.0:
                tier = "strong" if (p_val >= dynamic_threshold * 0.95 or local_z >= 3.0) else "weak"
                candidate_events.append({
                    'time': pt,
                    'delta': p_val,
                    'prominence': prom,
                    'local_z': float(round(local_z, 2)),
                    'tier': tier
                })

    yield {
        'is_complete': True,
        'progress': 1.0,
        'time_array': time_array,
        'diff_array': corrected_array if corrected_array else diff_array,
        'diff_array_raw': diff_array,
        'events_found': event_timestamps,
        'candidate_events': candidate_events,
        'threshold': dynamic_threshold,
        'max_threshold': max_delta_threshold,
        't_first': t_first
    }
