from moviepy.editor import VideoFileClip, vfx

# Updated path without special characters
input_path = r"E:\NilasRomance.mp4"
output_path = r"E:\Nila\NilasRomance_Reversed.mp4"

clip = VideoFileClip(input_path)
reversed_clip = clip.fx(vfx.time_mirror)
reversed_clip.write_videofile(output_path, codec="libx264", audio_codec="aac")

print("Video reversed successfully!")