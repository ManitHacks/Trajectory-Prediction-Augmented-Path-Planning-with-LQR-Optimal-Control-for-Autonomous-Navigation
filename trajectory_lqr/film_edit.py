"""Join the rendered frames into the finished film, with small captions and a credits card.

python -m trajectory_lqr.film_edit --frames runs/film/frames --out trajectory_lqr/results/film.mp4 [--step 2 for a draft from every other frame]
"""
import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FPS = 24
# start and end (s), as in film_render.py
CAPTIONS = [(0.4, 3.2, "Our car sets off", "Drive 2031 of the final test, replayed in real time"), (4.0, 7.6, "Kalman filter + LSTM + LQR driving", "Every car follows its recorded path from the simulator"),
            (8.3, 12.4, "What the LSTM expects", "Orange: its forecast paths for nearby cars, as recorded"), (19.9, 22.7, "Roof camera", ""), (30.8, 34.2, "Arrived without a crash", "")]
BEHIND = [(0.4, 3.6, "Our car sets off", "A drive by our Kalman filter + LSTM + LQR system, in real time"), (4.0, 7.4, "Changes to the middle lane", "There is a slower car ahead"),
          (8.6, 11.8, "Overtakes on the left", ""), (12.2, 14.6, "Changes back to the right lane", "Two more slow cars ahead"), (15.0, 18.2, "Passes both on their right", ""),
          (21.8, 25.0, "Straight over the first junction", ""), (37.6, 42.6, "Turns left at the second junction", ""), (43.8, 47.0, "Arrives without a crash", "")]
CREDITS = ["Motion: recorded from our model in the MetaDrive simulator", "Buildings, trees and street lamps are added scenery", "",
           "BMW: Blender Foundation demo scene     Car Concept: Khronos Group sample asset, CC BY 4.0", "130 by mononofu and Beetle/Fusca by soujagah (Sketchfab), CC BY 4.0", "Other vehicles: MetaDrive     Scenery and sky: Poly Haven     Rendered in Blender"]


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


def caption(im, t, captions):
    for a, b, title, sub in captions:
        if a <= t <= b:
            k = min(1, (t - a) / 0.35, (b - t) / 0.35)
            over = Image.new("RGBA", im.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(over)
            y = 930 if sub else 960
            wide = max(d.textlength(title, font=font(44, True)), d.textlength(sub, font=font(28)))
            d.rounded_rectangle((56, y - 14, 104 + wide, y + (104 if sub else 66)), 12, fill=(10, 12, 16, int(150 * k)))
            for text, f, dy in ((title, font(44, True), 0), (sub, font(28), 56)):
                d.text((82, y + dy + 2), text, font=f, fill=(0, 0, 0, int(170 * k)))
                d.text((80, y + dy), text, font=f, fill=(255, 255, 255, int(245 * k)))
            return Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, default=Path("runs/film/frames"))
    p.add_argument("--out", type=Path, default=Path("trajectory_lqr/results/film.mp4"))
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--behind", action="store_true", help="captions for the film shot from behind the car")
    a = p.parse_args()
    files = sorted(f for f in a.frames.glob("????.png") if a.step == 1 or int(f.stem) % a.step == 0)
    numbers = [int(f.stem) for f in files]
    gaps = [n for n, m in zip(numbers, numbers[1:]) if m - n != a.step]
    print(len(files), "frames, from", numbers[0], "to", numbers[-1], "gaps after", gaps)
    assert not gaps, "frames are missing"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS / a.step), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    last = None
    for f, n in zip(files, numbers):
        t = (n - 1) / FPS
        last = caption(Image.open(f).convert("RGB"), t, BEHIND if a.behind else CAPTIONS)
        fade = min(1, t / 0.4 + 0.02)
        ff.stdin.write((Image.blend(Image.new("RGB", last.size), last, fade) if fade < 1 else last).tobytes())
    card = Image.new("RGB", (1920, 1080), (12, 13, 15))
    d = ImageDraw.Draw(card)
    d.text((960, 330), "Trajectory prediction and planning", font=font(60, True), fill="white", anchor="mm")
    for i, line in enumerate(CREDITS):
        d.text((960, 450 + 52 * i), line, font=font(30), fill=(190, 193, 198), anchor="mm")
    rate = FPS // a.step
    for i in range(int(4.5 * rate)):
        ff.stdin.write(Image.blend(last, card, min(1, i / (0.6 * rate))).tobytes())
    ff.stdin.close()
    assert ff.wait() == 0
    print("saved", a.out, round(a.out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
