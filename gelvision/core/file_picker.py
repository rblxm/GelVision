import os
import glob
import platform
import subprocess

def pick_video_file():
    """Opens a native OS file dialog to select a video file."""
    if platform.system() == "Darwin":
        # macOS native AppleScript
        script = '''
        tell application "System Events"
            activate
            set theFile to choose file with prompt "Select a Video File:" of type {"public.movie", "public.mpeg-4", "public.avi", "com.apple.quicktime-movie"}
            POSIX path of theFile
        end tell
        '''
        try:
            result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True, check=True)
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return ""
    else:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4 *.mov *.avi *.mkv"), ("All Files", "*.*")],
            parent=root
        )
        root.destroy()
        return file_path

def pick_image_file():
    """Opens a native OS file dialog to select an image file."""
    if platform.system() == "Darwin":
        script = '''
        tell application "System Events"
            activate
            set theFile to choose file with prompt "Select an Image File:" of type {"public.image"}
            POSIX path of theFile
        end tell
        '''
        try:
            result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True, check=True)
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return ""
    else:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.tif *.tiff"), ("All Files", "*.*")],
            parent=root
        )
        root.destroy()
        return file_path

def get_recent_videos(base_dir):
    """Scans for recent video files in the workspace (AutoAnalysis)."""
    search_path = os.path.join(base_dir, "AutoAnalysis", "*.MP4")
    files = glob.glob(search_path) + glob.glob(search_path.replace('.MP4', '.mp4')) + glob.glob(os.path.join(base_dir, "AutoAnalysis", "*.mov"))
    files.sort(key=os.path.getmtime, reverse=True)
    return files

