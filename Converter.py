import subprocess

input_video = r"F:\www.5MovieRulz.flights - Mana Shankara Vara Prasad Garu (2026) Telugu DVDScr - x264 - AAC - 500MB.mkv"
output_video = r"E:\Mana_Shankara_Vara_Prasad_Garu_2026_DVD.avi"

command = [
    "ffmpeg",
    "-y",
    "-i", input_video,

    # Scale + pad + FORCE square pixels (VERY IMPORTANT)
    "-vf",
    "scale=720:576:force_original_aspect_ratio=decrease,"
    "pad=720:576:(ow-iw)/2:(oh-ih)/2,"
    "setsar=1",

    # XVID video (DVD player compatible)
    "-c:v", "libxvid",
    "-b:v", "1200k",
    "-maxrate", "1500k",
    "-bufsize", "2000k",
    "-pix_fmt", "yuv420p",

    # MP3 audio (DVD player compatible)
    "-c:a", "libmp3lame",
    "-b:a", "128k",
    "-ar", "44100",
    "-ac", "2",

    output_video
]

subprocess.run(command, check=True)
print("✅ Conversion completed successfully (DVD-player safe)")
