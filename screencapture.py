import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GObject
import cv2
import numpy as np
import time

Gst.init(None)

# Capture interval
CAPTURE_INTERVAL = 0.5
last_capture_time = 0

def on_new_sample(sink, data):
    global last_capture_time

    sample = sink.emit("pull-sample")
    buf = sample.get_buffer()
    caps = sample.get_caps()

    # Extract width/height
    width = caps.get_structure(0).get_value("width")
    height = caps.get_structure(0).get_value("height")

    # Read the frame data
    success, map_info = buf.map(Gst.MapFlags.READ)
    if not success:
        return Gst.FlowReturn.ERROR

    # Convert to numpy array
    frame = np.ndarray(
        (height, width, 3),
        buffer=map_info.data,
        dtype=np.uint8
    )
    buf.unmap(map_info)

    # Save frame every 0.5 seconds
    now = time.time()
    if now - last_capture_time >= CAPTURE_INTERVAL:
        filename = f"frame_{int(now)}.png"
        cv2.imwrite(filename, frame)
        print("Saved:", filename)
        last_capture_time = now

    return Gst.FlowReturn.OK


# GStreamer pipeline using Raspberry Pi hardware H.265 decode
pipeline_str = """
filesrc location=your_video.mp4 ! 
qtdemux ! 
h265parse ! 
v4l2h265dec capture-io-mode=dmabuf ! 
videoconvert n-threads=2 ! 
video/x-raw,format=BGR ! 
appsink name=sink emit-signals=true max-buffers=1 drop=true
"""

pipeline = Gst.parse_launch(pipeline_str)
appsink = pipeline.get_by_name("sink")
appsink.connect("new-sample", on_new_sample, None)

pipeline.set_state(Gst.State.PLAYING)

loop = GObject.MainLoop()
try:
    loop.run()
except KeyboardInterrupt:
    pipeline.set_state(Gst.State.NULL)
