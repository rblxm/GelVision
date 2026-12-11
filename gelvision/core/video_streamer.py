import cv2
import numpy as np

class VideoStreamer:
    def __init__(self, video_path):
        self.video_path = str(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {self.video_path}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps == 0 or np.isnan(self.fps):
            self.fps = 30.0  # Fallback
            
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.frame_count / self.fps

    def get_frame_at_sec(self, seconds):
        """Seek to a specific time and return the RGB frame."""
        frame_idx = int(seconds * self.fps)
        if frame_idx >= self.frame_count:
            frame_idx = self.frame_count - 1
            
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def extract_clip(self, start_sec: float, end_sec: float, max_width: int = 800):
        """
        Extracts a lightweight MP4 video snippet between start_sec and end_sec.
        Returns the encoded MP4 bytes for browser playback.
        """
        import tempfile
        import os
        
        start_frame = max(0, int(start_sec * self.fps))
        end_frame = min(self.frame_count - 1, int(end_sec * self.fps))
        if start_frame >= end_frame:
            return None
            
        scale_factor = min(1.0, max_width / float(self.width))
        out_w = int(self.width * scale_factor) & ~1
        out_h = int(self.height * scale_factor) & ~1
        
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(tmp_path, fourcc, float(self.fps), (out_w, out_h))
            if not out.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(tmp_path, fourcc, float(self.fps), (out_w, out_h))
                
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            curr = start_frame
            while curr <= end_frame:
                ret, frame = self.cap.read()
                if not ret:
                    break
                if scale_factor < 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                out.write(frame)
                curr += 1
                
            out.release()
            
            with open(tmp_path, 'rb') as f:
                clip_bytes = f.read()
            return clip_bytes
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def coarse_scan(self, sample_rate=1.0, start_sec=0.0, as_gray=False, callback=None, use_grab=True):
        """
        Scans the video at a given sample rate (frames per second of video).
        Yields (timestamp_sec, frame).
        If as_gray=True, yields single-channel grayscale directly to save memory & color conversion overhead.
        If use_grab=True, skips frames with cap.grab() sequentially instead of cap.set() seeks (fast screening).
        """
        start_frame = max(0, min(self.frame_count - 1, int(start_sec * self.fps)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        step_frames = max(1, int(self.fps / sample_rate))
        current_frame = start_frame
        
        while current_frame < self.frame_count:
            if current_frame != start_frame:
                if use_grab and (step_frames <= 300):
                    # Sequential hardware grab() skips decoding intermediate frames
                    for _ in range(step_frames - 1):
                        if not self.cap.grab():
                            return
                else:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = self.cap.read()
            if not ret:
                break
                
            timestamp = current_frame / self.fps
            if as_gray:
                processed_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                processed_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
            yield timestamp, processed_frame
            
            if callback:
                callback(current_frame / self.frame_count)
                
            current_frame += step_frames

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
