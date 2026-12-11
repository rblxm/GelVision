# GelVision

GelVision is a desktop analysis tool for hydrogel swelling and rupture experiments. It reads a video of a gel in a 90 mm Pyrex dish and reports when the gel ruptures, how the pieces separate over time, and the area of each fragment. It runs locally as a Streamlit web app in your browser.

## What It Does

1. Detects the dish and sets the pixel-to-millimeter scale.
2. Finds the parent gel at t = 0 and records its baseline area.
3. Scans the video for rupture events (frame-to-frame brightness changes).
4. Segments each fragment, tracks it through a lineage tree, and reports its area.
5. Exports the results to Excel and CSV, and figures to PNG and SVG.

## Requirements

- Python 3.10 or newer (tested on Python 3.13)
- macOS or Windows
- A video file (`.mp4` or `.mov`)

## Install and Run

macOS is the supported platform. Windows support is unfinished (see the Windows section below).

### macOS

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it, or run `git clone https://github.com/rblxm/GelVision.git`.
2. Open Terminal in the GelVision folder and make the launcher executable (only needed once):
   ```bash
   chmod +x run_gelvision.command
   ```
3. Double-click `run_gelvision.command` in Finder, or run it from Terminal:
   ```bash
   ./run_gelvision.command
   ```

On first run, the launcher creates a `venv/` folder and installs the packages in `requirements.txt`. This takes a few minutes. Later runs start faster. The app opens at `http://localhost:8501`.

If macOS blocks the script, or double-clicking does nothing, run it from Terminal instead. Type `bash `, drag `run_gelvision.command` into the Terminal window, and press Return. If macOS still blocks it, remove the download flag once from the GelVision folder:

```bash
xattr -d com.apple.quarantine run_gelvision.command
```

The first run prints progress while it installs packages. Wait until it shows the Streamlit address. The browser opens automatically; if it doesn't, open `http://localhost:8501` yourself.

### Windows

**Note:** Windows support is unfinished. The launcher and app run, but Windows video seeking is slow and the Windows setup has not been tested end to end. macOS is the supported platform for now.

1. Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/). Check **Add python.exe to PATH** during installation.
2. Download and unzip this repository, or clone it with Git.
3. Double-click `run_gelvision.bat`, or run it from a Command Prompt in the GelVision folder:
   ```cmd
   run_gelvision.bat
   ```

The launcher installs the required packages on every start and opens the app at `http://localhost:8501`.

### Manual Setup (Any Platform)

```bash
cd GelVision
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run gelvision/app.py --server.runOnSave=true
```

Always start Streamlit with `python -m streamlit run`. Stop the app with Ctrl+C in the terminal.

## Using the App

Open the app in your browser and follow the steps in the main panel. The sidebar holds the analysis parameters.

- **Step 1, Select Video:** Click **Browse Files...** to choose a video in the native file dialog. Videos in an `AutoAnalysis/` folder placed next to the GelVision folder also appear in the **Detected Videos** dropdown.
- **Step 2, Baseline Calibration:** Confirm the frame where the parent gel is intact. The app detects the dish, sets the scale, and measures the parent gel area. Adjust the baseline time with the slider if needed.
- **Step 3, Streaming Kinetic Analysis:** Click **Start**. The app scans the video and streams progress, speed, and an estimated time remaining. Candidate spikes appear in the live chart. Use **Pause** or **Stop** to control the scan.
- **Step 4, Candidate Review:** Inspect each candidate spike in slow motion. Click **Confirm as Rupture Event** or **Dismiss Candidate**.
- **Step 5, Mindmap and Fragment Inspector:** View the rupture lineage tree and inspect individual fragments.
- **Step 6, Rupture Event Frames:** Review the frames around each confirmed event. Events can be deleted.
- **Step 7, Export:** Download the lineage and event tables as `.xlsx`, and the raw frame data as `.csv`.

### Image Mode

Choose **Rupture (Image)** in the Assay Module dropdown to analyze a single micrograph. Upload a `.png`, `.tif`, or `.jpg` file to get the dish detection, fragment segmentation, and an Excel report.

## Sidebar Parameters

| Parameter | Default | Effect |
| :--- | :--- | :--- |
| Quick Scan | Off | Testing only. Samples one frame every 5 s for a fast preview. |
| Video Sampling Interval | 1.0 s | Time between analyzed frames: 2.0 s (fast), 1.0 s (standard), or 0.5 s (high precision). |
| Noise Threshold Sensitivity (σ) | 1.75 | Multiplier on the noise spread. Higher values require larger brightness changes to flag a rupture. |
| Shock Ceiling (Mean Δ) | 35.0 | Changes above this value are treated as external shocks (hands, spatulas, bumps) and ignored. |
| Min Fragment Size (mm²) | 3.0 | Smaller regions are rejected as dust or noise. |
| Dish Boundary Limit (%) | 78 | Excludes the meniscus and glass rim near the dish edge. |
| Chrominance Offset | 6.0 | Tunes the color test that rejects shadows and glare. |

## How It Works

### Scale and Dish Detection
The dish is found with a Hough circle transform on the blurred first frame. The scale is the dish diameter in pixels divided by 90 mm, giving pixels per millimeter.

### Parent Gel Calibration
At t = 0 the dish holds one intact gel disk. The app segments it, records its area A₀ in mm² and pixels, and sets the piece count to 1.

### Rupture Detection
For each sampled frame, the app computes the mean absolute gray-level change across the dish:

  δ(t) = mean over dish pixels of |I(t) - I(t - Δt)|

A rolling noise floor is estimated from quiet frames with a median and MAD (median absolute deviation):

  τ(t) = median(W) + clamp(σ · 1.4826 · MAD(W), 0.20, 1.0)

where W is a 60-second window of quiet-state values. A spike above τ is a candidate. After a confirmed event, the threshold is held for a short refractory period so the brightness step from the rupture does not corrupt the baseline.

### Flicker Correction
Room lighting and camera timing add a common-mode brightness oscillation. The app measures this on a water-only reference ring around the gel and removes it by least squares:

  δ_corr(t) = δ_raw(t) - β · r(t)

where r(t) is the reference signal and β is fitted by least squares.

### Fragment Segmentation
- Only pixels within the dish boundary limit (default 78% of the dish radius) are analyzed.
- Pixels are classified with CIE-Lab chrominance and HSV saturation to separate gel from shadows and glare.
- Morphological opening removes dust. Fragments below the minimum area are rejected.
- Round, small objects are rejected as solvent bubbles using circularity, C = 4π · Area / Perimeter².
- A marker-based watershed separates pieces that touch.

### Lineage Tracking
Each rupture event links a parent fragment to its daughters. For each event, the app reports a mass balance: the total daughter area compared with the parent area. The result is a lineage tree that can be viewed as an interactive mindmap or a Graphviz diagram.

## Output Files

- `.xlsx` workbook with sheets for the lineage tree, rupture events, final piece census, and metadata with calibration values.
- `.csv` files with per-frame kinetics and raw data.
- PNG (300 DPI) and SVG figures of the kinetics, swelling curve, and mindmap.

## Project Layout

```
GelVision/
├── .streamlit/config.toml        Theme settings
├── gelvision/
│   ├── app.py                    Streamlit interface and workflow
│   ├── assets/                   Logo and CSS
│   ├── components/live_chart/    Live chart component
│   └── core/
│       ├── dish_detector.py      Dish detection and scale
│       ├── segmenter.py          Parent gel and fragment segmentation
│       ├── kinetic_detector.py   Frame-difference rupture detection
│       ├── flicker_calibrator.py Common-mode flicker correction
│       ├── tracker.py            Fragment tracking and watershed
│       ├── lineage_tree.py       Rupture lineage tree and plots
│       ├── video_streamer.py     Frame reader (OpenCV)
│       └── file_picker.py        Native file dialogs
├── requirements.txt              Python dependencies
├── run_gelvision.command         macOS launcher
└── run_gelvision.bat             Windows launcher
```

## Troubleshooting

- **Port 8501 already in use:** Stop the old instance. The macOS launcher does this automatically. On Windows, close the old console window.
- **Video will not open:** Check that the file is `.mp4` or `.mov` and that it is not still being copied. Re-encode to H.264 if OpenCV cannot read it.
- **Scan is slow on Windows:** Seeking in some Windows video backends is slow. Lowering the scan resolution or using a video re-encoded with frequent keyframes can help.
- **Dependencies fail to install:** Confirm `python --version` (macOS: `python3 --version`) reports 3.10 or newer. On macOS, delete the `venv/` folder and run the launcher again. On Windows, reinstall Python with **Add python.exe to PATH** checked, then run the launcher again.

## Credits

Szczepanski Polymer Lab, Michigan State University.
