"""
gelvision/core/flicker_calibrator.py
=====================================
Pre-analysis oscillation characterization for GelVision.

PURPOSE
-------
Before rupture analysis begins, the light/camera induced oscillation that
contaminates the frame-delta signal must be characterized.  This module:

  1. Builds a water-only annular reference mask (the region between the gel
     boundary and the 75% dish-margin barrier) from the baseline frame.
  2. Reads a short calibration window of the video at the native camera frame
     rate.  No ruptures can have occurred yet, so the signal is clean.
  3. Computes the mean brightness of the reference region in each frame —
     the "common-mode" signal.
  4. Runs a Welch power spectral density (PSD) estimate on the common-mode
     signal to identify dominant periodic components (mains flicker, camera
     sensor roll-off beats, etc.).
  5. Returns a FlickerModel that the rupture detector uses to remove the
     common-mode signal from each sampled frame and to set an oscillation-
     aware noise floor.

MATHEMATICS
-----------
Let I_t be the mean brightness of the reference annulus at frame t.

  Common-mode signal:   cm_t = I_t

  Welch PSD:            P(f) = (2 / (K · N · F_s)) · |Σ_k DFT(w · x_k)|²
    where w is a Hann window, x_k is the k-th overlapping segment,
    N is the segment length, K is the number of segments, and F_s is the
    frame rate.

  RMS oscillation amplitude:
    σ_cm = √(mean(cm_t - mean(cm_t))²)

  Dominant flicker frequency f_pk: argmax P(f) for f > 0.5 Hz

  Normalised common-mode reference:
    r_t = (cm_t - median(cm_t)) / (median(cm_t) + ε)

  Common-mode corrected dish delta at sample time s:
    δ_corrected(s) = δ_raw(s) - β · r_s
    where β is fitted via least squares on the quiet calibration window.

ASSUMPTIONS
-----------
- No rupture occurs during the calibration window (enforced by caller).
- The reference annulus is water only during calibration.
- The common-mode contribution to the dish signal scales linearly with the
  reference signal (plausible for uniform, spatially coherent illumination).
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
from scipy.signal import welch
from gelvision.core.video_streamer import VideoStreamer


def build_reference_mask(
    baseline_frame: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    parent_gel_contour: Optional[np.ndarray],
    dish_margin_frac: float = 0.75,
    gel_dilation_px: int = 12
) -> np.ndarray:
    """
    Builds a binary mask selecting water-only pixels in the annulus between
    the gel boundary and the 75% dish margin circle.

    Parameters
    ----------
    baseline_frame : H×W×3 RGB array
    center : (cx, cy) dish centre in pixels
    radius : dish radius in pixels
    parent_gel_contour : OpenCV contour array for the parent gel, or None
    dish_margin_frac : outer boundary of reference annulus as a fraction of
                       the dish radius (default 0.75, matching the UI barrier)
    gel_dilation_px : margin in pixels added around the gel contour to avoid
                      including gel pixels at the edge

    Returns
    -------
    mask : H×W uint8 binary mask (1 = water reference, 0 = excluded)
    """
    h, w = baseline_frame.shape[:2]
    cx, cy = center
    outer_r = int(radius * dish_margin_frac)

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    # Annulus: inside the orange barrier, outside the dish centre core
    # We start from 20% of the radius to avoid any dark centre shadow.
    inner_r = int(radius * 0.20)
    ring_mask = ((dist <= outer_r) & (dist >= inner_r)).astype(np.uint8)

    # Remove gel pixels: draw the gel contour fill and dilate slightly
    if parent_gel_contour is not None:
        gel_layer = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(gel_layer, [parent_gel_contour], -1, 1, thickness=cv2.FILLED)
        if gel_dilation_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * gel_dilation_px + 1, 2 * gel_dilation_px + 1)
            )
            gel_layer = cv2.dilate(gel_layer, kernel, iterations=1)
        ring_mask = ring_mask & (1 - gel_layer)

    return ring_mask


def measure_reference_brightness_series(
    video_path: str,
    reference_mask: np.ndarray,
    start_sec: float,
    end_sec: float,
    fps_hint: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Reads every frame in [start_sec, end_sec] at the native camera frame rate
    and returns the mean brightness of the reference mask per frame.

    Parameters
    ----------
    video_path : path to the video file
    reference_mask : binary H×W mask from build_reference_mask
    start_sec, end_sec : window boundaries in seconds
    fps_hint : override for the detected frame rate (optional)

    Returns
    -------
    times : 1-D float array of frame timestamps (s)
    brightness : 1-D float array of mean reference-mask brightness (0–255)
    actual_fps : frame rate used
    """
    times = []
    brightness = []

    with VideoStreamer(video_path) as streamer:
        actual_fps = fps_hint if fps_hint else streamer.fps
        start_frame = max(0, int(start_sec * actual_fps))
        end_frame = min(streamer.frame_count - 1, int(end_sec * actual_fps))

        streamer.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame

        while frame_idx <= end_frame:
            ret, frame = streamer.cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Reference mask pixels only
            pixels = gray[reference_mask > 0].astype(np.float32)
            if len(pixels) > 0:
                times.append(frame_idx / actual_fps)
                brightness.append(float(np.mean(pixels)))
            frame_idx += 1

    return np.array(times), np.array(brightness), actual_fps


class FlickerModel:
    """
    Encapsulates the oscillation characterisation result.

    Attributes
    ----------
    fps : camera frame rate
    dominant_freq_hz : strongest periodic component in the common-mode signal
    dominant_period_sec : 1 / dominant_freq_hz
    rms_amplitude : root-mean-square oscillation amplitude in brightness units
    reference_median : median of the reference brightness series
    normalised_ref : (brightness - median) / median  (dimensionless)
    times : timestamp array of the calibration window
    beta : linear regression coefficient mapping normalised reference to dish delta
    noise_floor_sigma : MAD-derived noise floor estimated from quiet-window delta
    psd_freqs : frequency axis of the Welch PSD (Hz)
    psd_power : power spectral density array
    mask_pixel_count : number of reference pixels used
    calibration_window : (start_sec, end_sec) used for calibration
    """

    def __init__(
        self,
        fps: float,
        dominant_freq_hz: float,
        rms_amplitude: float,
        reference_median: float,
        normalised_ref: np.ndarray,
        times: np.ndarray,
        psd_freqs: np.ndarray,
        psd_power: np.ndarray,
        mask_pixel_count: int,
        calibration_window: Tuple[float, float],
        beta: float = 0.0,
        noise_floor_sigma: float = 0.0
    ):
        self.fps = fps
        self.dominant_freq_hz = dominant_freq_hz
        self.dominant_period_sec = 1.0 / dominant_freq_hz if dominant_freq_hz > 0 else float('inf')
        self.rms_amplitude = rms_amplitude
        self.reference_median = reference_median
        self.normalised_ref = normalised_ref
        self.times = times
        self.beta = beta
        self.noise_floor_sigma = noise_floor_sigma
        self.psd_freqs = psd_freqs
        self.psd_power = psd_power
        self.mask_pixel_count = mask_pixel_count
        self.calibration_window = calibration_window

    def remove_common_mode(
        self,
        frame_delta: float,
        frame_time: float
    ) -> float:
        """
        Subtracts the common-mode contribution from a dish-level frame delta.

        δ_corrected = δ_raw - β · r(t)

        where r(t) is the normalised reference at the nearest calibration
        frame time.  When no calibration is available r(t) = 0 (no-op).
        """
        if self.beta == 0.0 or len(self.times) == 0:
            return frame_delta
        nearest_idx = int(np.argmin(np.abs(self.times - frame_time)))
        r_t = float(self.normalised_ref[nearest_idx]) if nearest_idx < len(self.normalised_ref) else 0.0
        return frame_delta - self.beta * r_t

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            'fps': self.fps,
            'dominant_freq_hz': round(self.dominant_freq_hz, 4),
            'dominant_period_sec': round(self.dominant_period_sec, 4),
            'rms_amplitude': round(self.rms_amplitude, 4),
            'reference_median_brightness': round(self.reference_median, 2),
            'reference_pixel_count': self.mask_pixel_count,
            'beta_common_mode': round(self.beta, 6),
            'noise_floor_sigma': round(self.noise_floor_sigma, 4),
            'calibration_window_sec': self.calibration_window
        }


def calibrate_flicker(
    video_path: str,
    baseline_frame: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    parent_gel_contour: Optional[np.ndarray],
    baseline_sec: float,
    dish_margin_frac: float = 0.75,
    calibration_window_sec: float = 15.0,
    roi_size: int = 512
) -> FlickerModel:
    """
    Full flicker calibration pipeline.

    Steps
    -----
    1. Build the water-only reference mask.
    2. Read the full-frame-rate brightness series for the calibration window.
    3. Welch PSD to identify dominant periodic component.
    4. Compute RMS oscillation amplitude.
    5. Build a low-resolution dish delta series at native frame rate over the
       same window (no gel interference — all pre-rupture).
    6. Fit β = cov(dish_delta, ref_norm) / var(ref_norm) via least squares.
    7. Estimate noise_floor_sigma as 1.4826 × MAD of corrected dish deltas.

    Returns
    -------
    FlickerModel
    """
    # Step 1: Reference mask
    reference_mask = build_reference_mask(
        baseline_frame, center, radius, parent_gel_contour,
        dish_margin_frac=dish_margin_frac
    )
    mask_px = int(np.count_nonzero(reference_mask))

    end_sec = baseline_sec + calibration_window_sec

    # Step 2: Full-rate brightness series and dish delta series in a single sequential pass
    cx, cy = center
    roi_half = roi_size // 2
    Y5, X5 = np.ogrid[:roi_size, :roi_size]
    dish_mask_512 = ((X5 - roi_half) ** 2 + (Y5 - roi_half) ** 2 < (roi_half * 0.90) ** 2).astype(np.uint8)
    dish_px = max(1, int(np.count_nonzero(dish_mask_512)))

    times_list = []
    brightness_list = []
    dish_times_list = []
    dish_deltas_list = []

    with VideoStreamer(video_path) as streamer:
        actual_fps = streamer.fps
        start_frame = max(0, int(baseline_sec * actual_fps))
        end_frame = min(streamer.frame_count - 1, int(end_sec * actual_fps))

        img_w, img_h = streamer.width, streamer.height
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(img_w, cx + radius)
        y2 = min(img_h, cy + radius)

        streamer.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame
        prev_roi = None

        while frame_idx <= end_frame:
            ret, frame = streamer.cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Reference mask brightness
            pixels = gray[reference_mask > 0].astype(np.float32)
            if len(pixels) > 0:
                times_list.append(frame_idx / actual_fps)
                brightness_list.append(float(np.mean(pixels)))

            # Dish ROI delta
            roi = gray[y1:y2, x1:x2]
            small = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_NEAREST) * dish_mask_512
            if prev_roi is not None:
                d = float(np.sum(cv2.absdiff(small, prev_roi)) / dish_px)
                dish_times_list.append(frame_idx / actual_fps)
                dish_deltas_list.append(d)

            prev_roi = small
            frame_idx += 1

    times = np.array(times_list)
    brightness = np.array(brightness_list)
    dish_times = np.array(dish_times_list)
    dish_deltas = np.array(dish_deltas_list)

    if len(brightness) < 10:
        # Not enough frames — return a null model
        return FlickerModel(
            fps=actual_fps,
            dominant_freq_hz=0.0,
            rms_amplitude=0.0,
            reference_median=float(np.median(brightness)) if len(brightness) > 0 else 128.0,
            normalised_ref=np.array([]),
            times=np.array([]),
            psd_freqs=np.array([]),
            psd_power=np.array([]),
            mask_pixel_count=mask_px,
            calibration_window=(baseline_sec, end_sec)
        )

    # Step 3: Welch PSD
    # nperseg: aim for ~0.5 s segments, capped at total window length
    nperseg = min(len(brightness), max(16, int(actual_fps * 0.5)))
    freqs, psd = welch(brightness, fs=actual_fps, nperseg=nperseg, window='hann', average='mean')

    # Dominant frequency above 0.5 Hz (exclude DC and very slow drift)
    ac_mask = freqs >= 0.5
    if np.any(ac_mask):
        pk_idx = int(np.argmax(psd[ac_mask]))
        dominant_freq_hz = float(freqs[ac_mask][pk_idx])
    else:
        dominant_freq_hz = 0.0

    # Step 4: RMS amplitude
    brightness_demeaned = brightness - float(np.mean(brightness))
    rms_amplitude = float(np.sqrt(np.mean(brightness_demeaned ** 2)))
    reference_median = float(np.median(brightness))

    # Normalised reference (dimensionless: Δbrightness / median_brightness)
    normalised_ref = (brightness - reference_median) / (reference_median + 1e-6)

    # Step 5: Fit β via least-squares interpolating ref to dish sample times
    beta = 0.0
    if len(dish_times) >= 5 and len(normalised_ref) >= 5:
        # Align: for each dish delta time, find the nearest ref sample
        ref_at_dish = np.array([
            float(normalised_ref[int(np.argmin(np.abs(times - t)))])
            for t in dish_times
        ])
        var_ref = float(np.var(ref_at_dish))
        if var_ref > 1e-10:
            beta = float(np.cov(dish_deltas, ref_at_dish)[0, 1] / var_ref)

    # Step 7: Noise floor via MAD on common-mode corrected dish deltas
    corrected_deltas = dish_deltas - beta * np.array([
        float(normalised_ref[int(np.argmin(np.abs(times - t)))])
        for t in dish_times
    ]) if len(dish_times) > 0 and len(normalised_ref) > 0 else dish_deltas

    if len(corrected_deltas) >= 5:
        med = float(np.median(corrected_deltas))
        mad = float(np.median(np.abs(corrected_deltas - med)))
        noise_floor_sigma = max(mad * 1.4826, 0.06)
    else:
        noise_floor_sigma = 0.15

    return FlickerModel(
        fps=actual_fps,
        dominant_freq_hz=dominant_freq_hz,
        rms_amplitude=rms_amplitude,
        reference_median=reference_median,
        normalised_ref=normalised_ref,
        times=times,
        psd_freqs=freqs,
        psd_power=psd,
        mask_pixel_count=mask_px,
        calibration_window=(baseline_sec, end_sec),
        beta=beta,
        noise_floor_sigma=noise_floor_sigma
    )
