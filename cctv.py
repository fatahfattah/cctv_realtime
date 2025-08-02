#!/usr/bin/env python3
import cv2
import numpy as np
import argparse
import os
from datetime import datetime
from deep_translator import GoogleTranslator
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import threading
import queue
import time
from concurrent.futures import ThreadPoolExecutor
import logging
import sys
import tkinter as tk
import subprocess
import imageio_ffmpeg as ffmpeg


# Utility to get resource path for PyInstaller bundles
def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

# Font paths by OS priority
# Always look for the font in the same directory as the script or executable
if getattr(sys, 'frozen', False):
    # Running as a bundled executable
    BASE_DIR = os.path.dirname(sys.executable)
else:
    # Running as a script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_PATHS = [
    resource_path("font.ttf")
]

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("cctv.log"),
        logging.StreamHandler()
    ]
)

def add_scanlines(frame, line_thickness=1, line_gap=4, alpha=0.15):
    """
    Overlay horizontal scanlines on the frame.
    :param frame: np.ndarray, the image/frame
    :param line_thickness: int, thickness of each scanline
    :param line_gap: int, gap between scanlines
    :param alpha: float, opacity of the scanlines (0-1)
    :return: np.ndarray, frame with scanlines
    """
    overlay = frame.copy()
    for y in range(0, frame.shape[0], line_thickness + line_gap):
        cv2.rectangle(overlay, (0, y), (frame.shape[1], y + line_thickness), (0, 0, 0), -1)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

class HighPerformanceCCTVProcessor:
    def __init__(self, model_path='yolo11n.pt', use_threading=True, detection_interval=10, logo_path='logo.png', use_scanlines=False, extra_model_path=None):
        """
        Initialize high-performance CCTV processor.
        
        Args:
            model_path: YOLO model path (use yolo11n.pt for maximum speed)
            use_threading: Enable multi-threading for detection
            detection_interval: Frames between detections (higher = faster)
            logo_path: Path to logo image to overlay at top right (default: logo.png)
        """
        self.model = None
        self.model_path = model_path
        self.font_large = None
        self.font_small = None
        self.use_threading = use_threading
        self.detection_interval = detection_interval
        self.logo_path = logo_path
        self.logo_img = None
        self.screen_width, self.screen_height = self._get_screen_resolution()
        self._load_logo()
        
        # Threading components
        self.frame_queue = queue.Queue(maxsize=2)
        self.detection_queue = queue.Queue(maxsize=2)
        self.latest_detections = []
        self.detection_thread = None
        self.running = False
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_timer = time.time()
        self.current_fps = 0
        
        self.extra_model_path = extra_model_path
        self.extra_model = None
        self._init_fonts()
        self.use_scanlines = use_scanlines
        # Load extra model if specified
        if self.extra_model_path:
            try:
                extra_model_path = resource_path(self.extra_model_path)
                self.extra_model = YOLO(extra_model_path)
                logging.info(f"Loaded extra model: {extra_model_path}: {self.extra_model.names}")
            except Exception as e:
                logging.error(f"Failed to load extra model: {self.extra_model_path} - {e}")
        
    def _init_fonts(self):
        """Initialize fonts for text rendering."""
        for path in FONT_PATHS:
            if os.path.exists(path):
                logging.info(f"Using font: {path}")
                try:
                    self.font_large = ImageFont.truetype(path, 18)  
                    self.font_small = ImageFont.truetype(path, 11)  
                    return
                except Exception as e:
                    logging.error(f"Font error: {e}")
                    continue
        
        logging.warning("Using OpenCV text rendering for maximum performance")
    
    def load_yolo(self):
        """Load YOLO11 model with optimizations."""
        try:
            logging.info(f"Loading YOLO11 model: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # Optimization settings
            self.model.overrides['verbose'] = False
            self.model.overrides['save'] = False
            self.model.overrides['show'] = False
            
            # Warm up the model
            logging.info("Warming up model...")
            dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = self.model(dummy_frame, conf=0.5, verbose=False)
            logging.info(f"Model loaded and warmed up!\nLoaded classes: {self.model.names}")
            
        except Exception as e:
            logging.error(f"Error loading model: {e}", exc_info=True)
            raise
    
    def _reconnect_camera(self, camera_id, retries=5, delay=5):
        """Attempt to reconnect to the camera."""
        for attempt in range(retries):
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                logging.info("Camera reconnected.")
                return cap
            logging.warning(f"Camera reconnect attempt {attempt+1} failed. Retrying in {delay}s...")
            time.sleep(delay)
        logging.error("Failed to reconnect camera after multiple attempts.")
        return None

    def detect_objects_threaded(self):
        """Threaded detection worker with error handling."""
        while self.running:
            try:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get_nowait()
                    detections = self._detect_objects_fast(frame)
                    self.latest_detections = detections
                    while not self.frame_queue.empty():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            break
                time.sleep(0.001)
            except queue.Empty:
                time.sleep(0.01)
            except Exception as e:
                logging.error(f"Detection thread error: {e}", exc_info=True)
    
    def _detect_objects_fast(self, frame, confidence_threshold=0.4):
        """Optimized object detection with error handling. Runs both main and extra model if available. Returns (label, confidence, (x, y, w, h), source) where source is 'main' or 'extra'."""
        detections = []
        # Main model
        if self.model is not None:
            try:
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame_small = cv2.resize(frame, (new_width, new_height))
                else:
                    frame_small = frame
                    scale = 1.0
                results = self.model(frame_small, conf=confidence_threshold, verbose=False, device='0' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu')
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes
                        for box in boxes:
                            try:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                if scale != 1.0:
                                    x1, y1, x2, y2 = x1/scale, y1/scale, x2/scale, y2/scale
                                confidence = float(box.conf[0].cpu().numpy())
                                class_id = int(box.cls[0].cpu().numpy())
                                x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                                if hasattr(self.model, 'names') and class_id in self.model.names:
                                    label = self.model.names[class_id]
                                else:
                                    label = f"class_{class_id}"
                                detections.append((label, confidence, (x, y, w, h), 'main'))
                            except Exception as e:
                                logging.error(f"Detection box error: {e}", exc_info=True)
            except Exception as e:
                logging.error(f"Fast detection error: {e}", exc_info=True)
        # Extra model
        if self.extra_model is not None:
            try:
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640 / width
                    new_width = 640
                    new_height = int(height * scale)
                    frame_small = cv2.resize(frame, (new_width, new_height))
                else:
                    frame_small = frame
                    scale = 1.0
                results = self.extra_model(frame_small, conf=confidence_threshold, verbose=False, device='0' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu')
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes
                        for box in boxes:
                            try:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                if scale != 1.0:
                                    x1, y1, x2, y2 = x1/scale, y1/scale, x2/scale, y2/scale
                                confidence = float(box.conf[0].cpu().numpy())
                                class_id = int(box.cls[0].cpu().numpy())
                                if hasattr(self.extra_model, 'names') and class_id in self.extra_model.names:
                                    label = self.extra_model.names[class_id]
                                else:
                                    label = f"extra_class_{class_id}"
                                x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                                detections.append((label, confidence, (x, y, w, h), 'extra'))
                            except Exception as e:
                                logging.error(f"Extra model detection box error: {e}", exc_info=True)
            except Exception as e:
                logging.error(f"Extra model fast detection error: {e}", exc_info=True)
        return detections

    def _load_logo(self):
        """Load logo image if available."""
        logo_path = resource_path(self.logo_path)
        if os.path.exists(logo_path):
            try:
                logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
                if logo is not None:
                    self.logo_img = logo
                    logging.info(f"Loaded logo from {logo_path}")
                else:
                    logging.warning(f"Logo file found but could not be loaded: {logo_path}")
            except Exception as e:
                logging.error(f"Error loading logo: {e}", exc_info=True)
        else:
            logging.info(f"No logo file found at {logo_path}, skipping logo overlay.")

    def render_frame_fast(self, frame, detections, frame_count):
        height, width = frame.shape[:2]
        frame = cv2.convertScaleAbs(frame, alpha=0.9, beta=-10)
        camera_name = "CAM-1"
        now = datetime.now()
        time_str = now.strftime("%H:%M:%S")
        cv2.putText(frame, time_str, (width - 120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, "CAM-1", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        # Overlay logo at bottom right if available
        if self.logo_img is not None:
            logo = self.logo_img
            logo_h = 60
            scale = logo_h / logo.shape[0]
            logo_w = int(logo.shape[1] * scale)
            logo_resized = cv2.resize(logo, (logo_w, logo_h), interpolation=cv2.INTER_AREA)
            y2 = height - 10
            y1 = y2 - logo_h
            x2 = width - 10
            x1 = x2 - logo_w
            if x1 >= 0 and y1 >= 0:
                roi = frame[y1:y2, x1:x2]
                if logo_resized.shape[2] == 4:
                    alpha_logo = logo_resized[:, :, 3] / 255.0
                    alpha_frame = 1.0 - alpha_logo
                    for c in range(3):
                        roi[:, :, c] = (alpha_logo * logo_resized[:, :, c] + alpha_frame * roi[:, :, c]).astype(np.uint8)
                else:
                    roi[:] = logo_resized[:, :, :3]
                frame[y1:y2, x1:x2] = roi
        tracking_id = 1
        for label, confidence, (x, y, w, h), source in detections:
            if source == 'extra':
                color = (255, 200, 100)  # light blue (BGR)
            else:
                color = (0,255,0)
                
            x, y, w, h = max(0, x), max(0, y), max(1, w), max(1, h)
            if x + w > width:
                w = width - x
            if y + h > height:
                h = height - y
            try:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                text = f"{label} {confidence:.2f} ID-{tracking_id}"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(frame, (x, y - 20), (x + text_size[0], y), (0, 0, 0), -1)
                cv2.putText(frame, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            except Exception as e:
                logging.error(f"Render error: {e}", exc_info=True)
            tracking_id += 1
        if self.use_scanlines:
            frame = add_scanlines(frame, line_thickness=1, line_gap=2, alpha=0.15)
        return frame
    
    def update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.fps_timer >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_timer)
            self.fps_counter = 0
            self.fps_timer = current_time
    
    def _get_screen_resolution(self):
        try:
            if not hasattr(self, '_tk_root'):
                self._tk_root = tk.Tk()
                self._tk_root.withdraw()
            width = self._tk_root.winfo_screenwidth()
            height = self._tk_root.winfo_screenheight()
            return width, height
        except Exception as e:
            logging.warning(f"Could not determine screen resolution: {e}")
            return 1280, 720  # fallback default

    def _setup_camera(self, camera_id, target_fps, camera_width=None, camera_height=None):
        """Setup camera with proper resolution and FOURCC settings."""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logging.error(f"Error: Could not open camera {camera_id}")
            cap = self._reconnect_camera(camera_id)
            if cap is None:
                return None
        
        # Enhanced camera configuration with better error handling
        if camera_width is not None and camera_height is not None:
            logging.info(f"Setting camera resolution to {camera_width}x{camera_height}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
            
            # Verify the settings were applied
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if actual_width != camera_width or actual_height != camera_height:
                logging.warning(f"Camera resolution not set correctly. Requested: {camera_width}x{camera_height}, Actual: {actual_width}x{actual_height}")
                # Try alternative approach for macOS
                cap.release()
                cap = cv2.VideoCapture(camera_id)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
                cap.set(cv2.CAP_PROP_FPS, target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Try different FOURCC codes for macOS
                fourcc_options = [
                    cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'),
                    cv2.VideoWriter_fourcc('Y', 'U', 'Y', 'V'),
                    cv2.VideoWriter_fourcc('U', 'Y', 'V', 'Y'),
                    cv2.VideoWriter_fourcc('B', 'G', 'R', '3')
                ]
                
                for fourcc in fourcc_options:
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
                        # Read a test frame to see if it works
                        ret, test_frame = cap.read()
                        if ret and test_frame is not None:
                            logging.info(f"Successfully set FOURCC: {fourcc}")
                            break
                    except Exception as e:
                        logging.warning(f"FOURCC {fourcc} failed: {e}")
                        continue
                
                # Verify again
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                logging.info(f"Final camera resolution: {actual_width}x{actual_height}")
        else:
            # Use screen resolution as fallback
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.screen_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.screen_height)
        
        cap.set(cv2.CAP_PROP_FPS, target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        return cap

    def _setup_recording(self, output_path, target_fps, width, height, save_recording=False):
        """Setup video recording with proper configuration."""
        out = None
        recording = False
        if save_recording:
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"cctv_recording_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
            recording = True
            logging.info(f"Recording to: {output_path}")
        return out, recording, output_path

    def _handle_key_press(self, key, recording, out, output_path, target_fps, width, height, result_frame):
        """Handle key press events for both camera and video modes."""
        if key == ord('q'):
            return 'quit'
        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            screenshot_path = f"cctv_frame_{timestamp}.jpg"
            try:
                cv2.imwrite(screenshot_path, result_frame)
                logging.info(f"Screenshot saved: {screenshot_path}")
            except Exception as e:
                logging.error(f"Screenshot error: {e}", exc_info=True)
        elif key == ord('r'):
            if not recording:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"cctv_recording_{timestamp}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
                recording = True
                logging.info(f"Started recording: {output_path}")
            else:
                recording = False
                if out:
                    out.release()
                    out = None
                logging.info("Stopped recording")
        elif key == ord('d'):
            return 'toggle_detection'
        
        return recording, out, output_path

    def _process_frame(self, frame, frame_count, detection_enabled):
        """Process a single frame with detection and rendering."""
        if detection_enabled:
            if self.use_threading:
                if frame_count % self.detection_interval == 0:
                    if not self.frame_queue.full():
                        try:
                            self.frame_queue.put_nowait(frame.copy())
                        except Exception as e:
                            logging.error(f"Frame queue error: {e}", exc_info=True)
                detections = self.latest_detections
            else:
                if frame_count % self.detection_interval == 0 or frame_count == 1:
                    detections = self._detect_objects_fast(frame)
                else:
                    detections = []
        else:
            detections = []
            
        result_frame = self.render_frame_fast(frame, detections, frame_count)
        self.update_fps()
        return result_frame

    def _cleanup_resources(self, cap, out, detection_thread=None):
        """Clean up resources properly."""
        if detection_thread:
            self.running = False
            detection_thread.join(timeout=1.0)
        if cap:
            cap.release()
        if out:
            out.release()
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            logging.error(f"Destroy windows error: {e}", exc_info=True)

    def process_camera_high_performance(self, camera_id=0, target_fps=60, save_recording=False, output_path=None, camera_width=None, camera_height=None, vertical_mode=False):
        """Ultra high-performance camera processing with dynamic resolution selection and live adaptation to screen changes."""
        cap = self._setup_camera(camera_id, target_fps, camera_width, camera_height)
        if cap is None:
            return
        
        self.screen_width, self.screen_height = self._get_screen_resolution()
        
        # Get final camera properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logging.info(f"Camera: {width}x{height} @ {fps} FPS (screen: {self.screen_width}x{self.screen_height})")
        logging.info(f"Target FPS: {target_fps}")
        logging.info("Controls: 'q'=quit, 's'=screenshot, 'r'=record, 'd'=toggle detection")
        
        try:
            self.load_yolo()
        except Exception as e:
            logging.error(f"Model load failed: {e}", exc_info=True)
            return
            
        if self.use_threading:
            self.running = True
            self.detection_thread = threading.Thread(target=self.detect_objects_threaded, daemon=True)
            self.detection_thread.start()
            logging.info("Multi-threaded detection enabled")
            
        out, recording, output_path = self._setup_recording(output_path, target_fps, width, height, save_recording)
        
        frame_count = 0
        detection_enabled = True
        target_frame_time = 1.0 / target_fps
        last_screen_resolution = (self.screen_width, self.screen_height)
        
        try:
            window_name = 'High-Performance CCTV'
            cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            
            while True:
                loop_start = time.time()
                
                # Check for screen resolution change every 30 frames
                if frame_count % 30 == 0:
                    new_screen_width, new_screen_height = self._get_screen_resolution()
                    if (new_screen_width, new_screen_height) != last_screen_resolution:
                        logging.info(f"Screen resolution changed: {last_screen_resolution} -> {(new_screen_width, new_screen_height)}. Updating camera and overlays.")
                        # Update camera resolution
                        cap.release()
                        cap = self._setup_camera(camera_id, target_fps, camera_width, camera_height)
                        if cap is None:
                            break
                        
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        
                        # Reinitialize video writer if recording
                        if recording and out is not None:
                            out.release()
                            out, _, _ = self._setup_recording(output_path, target_fps, width, height, True)
                            
                        self.screen_width, self.screen_height = new_screen_width, new_screen_height
                        last_screen_resolution = (new_screen_width, new_screen_height)
                        
                try:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        logging.warning("Failed to capture frame. Attempting to reconnect camera...")
                        cap.release()
                        cap = self._reconnect_camera(camera_id)
                        if cap is None:
                            break
                        continue
                except Exception as e:
                    logging.error(f"Camera read error: {e}", exc_info=True)
                    break
                    
                frame_count += 1
                if vertical_mode:
                    result_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                    result_frame = self._process_frame(result_frame, frame_count, detection_enabled)
                else:
                    result_frame = self._process_frame(frame, frame_count, detection_enabled)

                
                if recording and out is not None:
                    try:
                        out.write(result_frame)
                    except Exception as e:
                        logging.error(f"Recording write error: {e}", exc_info=True)
                        
                try:
                    cv2.imshow(window_name, result_frame)
                except Exception as e:
                    logging.error(f"Display error: {e}", exc_info=True)
                    
                key = cv2.waitKey(1) & 0xFF
                result = self._handle_key_press(key, recording, out, output_path, target_fps, width, height, result_frame)
                
                if result == 'quit':
                    break
                elif result == 'toggle_detection':
                    detection_enabled = not detection_enabled
                    logging.info(f"Detection {'enabled' if detection_enabled else 'disabled'}")
                else:
                    recording, out, output_path = result
                    
                elapsed = time.time() - loop_start
                if elapsed < target_frame_time:
                    time.sleep(target_frame_time - elapsed)
                    
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
        except Exception as e:
            logging.error(f"Main loop error: {e}", exc_info=True)
        finally:
            self._cleanup_resources(cap, out, self.detection_thread if self.use_threading else None)
            logging.info(f"Final average FPS: {self.current_fps:.1f}")
    
    def mux_audio(self, original_video, video_no_audio, output_video):
        # Use ffmpeg to mux the original audio with the processed video
        ffmpeg_path = ffmpeg.get_ffmpeg_exe() 
        command = [
            ffmpeg_path,
            '-y',  # overwrite output
            '-i', video_no_audio,
            '-i', original_video,
            '-c:v', 'copy',  # Copy the video stream
            '-c:a', 'aac',   # Encode audio with AAC
            '-map', '0:v:0', # Take video from first input
            '-map', '1:a:0', # Take audio from second input
            output_video
        ]
        subprocess.run(command, check=True)

    def process_video_file(self, video_path, target_fps=60, save_recording=True, output_path=None):
        """Process frames from a video file as if it were a camera input."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.error(f"Error: Could not open video file {video_path}")
            return
            
        # Get original video properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logging.info(f"Video: {width}x{height} @ {original_fps} FPS, {total_frames} frames")
        logging.info(f"Processing at original FPS: {original_fps}")
        
        window_name = f"CCTV - {video_path}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        out, recording, output_path = self._setup_recording(output_path, original_fps, width, height, save_recording)
        
        frame_count = 0
        detection_enabled = True
        frame_delay = 1.0 / original_fps if original_fps > 0 else 1.0 / 30.0
        
        try:
            self.load_yolo()
        except Exception as e:
            logging.error(f"Model load failed: {e}", exc_info=True)
            return
            
        try:
            while cap.isOpened():
                loop_start = time.time()
                
                ret, frame = cap.read()
                if not ret:
                    logging.info("End of video reached")
                    break
                    
                frame_count += 1
                
                result_frame = self._process_frame(frame, frame_count, detection_enabled)
                
                # Write to output video if recording
                if recording and out is not None:
                    try:
                        out.write(result_frame)
                    except Exception as e:
                        logging.error(f"Recording write error: {e}", exc_info=True)
                        
                # Display frame
                try:
                    cv2.imshow(window_name, result_frame)
                except Exception as e:
                    logging.error(f"Display error: {e}", exc_info=True)
                    
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                result = self._handle_key_press(key, recording, out, output_path, original_fps, width, height, result_frame)
                
                if result == 'quit':
                    break
                elif result == 'toggle_detection':
                    detection_enabled = not detection_enabled
                    logging.info(f"Detection {'enabled' if detection_enabled else 'disabled'}")
                else:
                    recording, out, output_path = result
                    
                # Maintain original video timing
                elapsed = time.time() - loop_start
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)
                    
            cap.release()
            if out:
                out.release()
                
            # If we recorded a video, try to preserve audio
            if recording and output_path and os.path.exists(output_path):
                try:
                    final_output = output_path.replace('.mp4', '_with_audio.mp4')
                    self.mux_audio(video_path, output_path, final_output)
                    logging.info(f"Final video with audio: {final_output}")
                except Exception as e:
                    logging.error(f"Failed to add audio: {e}")
                    logging.info(f"Video without audio: {output_path}")
                    
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
        except Exception as e:
            logging.error(f"Main loop error: {e}", exc_info=True)
        finally:
            self._cleanup_resources(cap, out)


def main():
    parser = argparse.ArgumentParser(description='High-Performance CCTV with YOLO11 targeting 60 FPS')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--video', type=str, default=None, help='Path to video file (overrides camera if set)')
    parser.add_argument('--fps', type=int, default=60, help='Target FPS (default: 60)')
    parser.add_argument('--record', action='store_true', help='Start recording')
    parser.add_argument('--output', help='Output video file')
    parser.add_argument('--model', default='yolo11n.pt', help='YOLO model (use yolo11n.pt for max speed)')
    parser.add_argument('--no-threading', action='store_true', help='Disable multi-threading')
    parser.add_argument('--detection-interval', type=int, default=5, help='Frames between detections (higher = faster)')
    parser.add_argument('--logo', default='logo.png', help='Path to logo image for overlay (default: logo.png)')
    parser.add_argument('--enable-scanlines', action='store_true', help='Enable scanline effect (CRT style)')
    parser.add_argument('--camera-width', type=int, default=None, help='Set camera CAP_PROP_FRAME_WIDTH (overrides screen size)')
    parser.add_argument('--camera-height', type=int, default=None, help='Set camera CAP_PROP_FRAME_HEIGHT (overrides screen size)')
    parser.add_argument('--extra-model', default=None, help='Path to extra YOLO model for additional inference')
    parser.add_argument('--vertical', action='store_true', help='Enable vertical mode (rotate 90° and resize to 1080x1920)')
    
    args = parser.parse_args()
    
    processor = HighPerformanceCCTVProcessor(
        model_path=args.model,
        use_threading=not args.no_threading,
        detection_interval=args.detection_interval,
        logo_path=args.logo,
        use_scanlines=args.enable_scanlines,
        extra_model_path=args.extra_model
    )
    
    if args.video:
        processor.process_video_file(
            video_path=args.video,
            target_fps=args.fps,
            save_recording=args.record,
            output_path=args.output
        )
    else:
        processor.process_camera_high_performance(
            camera_id=args.camera,
            target_fps=args.fps,
            save_recording=args.record,
            output_path=args.output,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            vertical_mode=args.vertical
        )


if __name__ == "__main__":
    main()