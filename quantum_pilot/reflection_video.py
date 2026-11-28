"""Render the saved paired LunarLander replay from actual Box2D poses."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 1440, 810, 30
PANEL_W, PANEL_H = 452, 491
BG, TEXT, MUTED = "#080e1b", "#f0f6ff", "#a2b6d3"
NAMES = {
    "rbf_baseline": ("CLASSICAL RBF", "#ffc77c"),
    "quantum_baseline": ("QUANTUM", "#b8a8ff"),
    "quantum_reflection_kernel": ("QUANTUM + MIRROR", "#69f2d3"),
}
ACTIONS = ("COAST", "LEFT ENGINE", "MAIN ENGINE", "RIGHT ENGINE")
OUTCOMES = {"landed": "LANDED", "crash": "CRASH", "out_of_bounds": "OUT OF BOUNDS",
            "timeout": "TIME LIMIT"}


@lru_cache
def font(size, bold=False):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        for path in (Path("C:/Windows/Fonts") / name, name):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def label(draw, xy, value, size, color=TEXT, bold=False, anchor=None):
    draw.text(xy, value, fill=color, font=font(size, bold), anchor=anchor)


@lru_cache
def sky():
    canvas = Image.new("RGB", (PANEL_W, PANEL_H))
    draw = ImageDraw.Draw(canvas)
    for y in range(PANEL_H):
        draw.line((0, y, PANEL_W, y), fill=(7 + y // 34, 13 + y // 25, 28 + y // 14))
    rng = random.Random(320)
    for _ in range(150):
        x, y = rng.randrange(PANEL_W), rng.randrange(386)
        glow = rng.randrange(55, 172)
        draw.point((x, y), fill=(glow, min(glow + 20, 255), min(glow + 42, 255)))
    for radius in range(43, 0, -1):
        light = (43 - radius) / 43
        draw.ellipse((351 - radius, 94 - radius, 351 + radius, 94 + radius),
                     fill=(int(13 + 20 * light), int(29 + 41 * light), int(52 + 63 * light)))
    draw.arc((308, 51, 394, 137), 181, 328, fill="#527b9c", width=2)
    return canvas


def ship(draw, x, y, angle, color, action, step):
    cosine, sine = math.cos(angle), math.sin(angle)

    def rotate(points):
        return [(x + dx * cosine + dy * sine, y - dx * sine + dy * cosine) for dx, dy in points]

    if action == 2:
        length = 27 + 10 * abs(math.sin(step * 2))
        draw.polygon(rotate([(-7, 7), (0, length), (7, 7)]), fill="#ff925d")
        draw.polygon(rotate([(-4, 7), (0, length * .66), (4, 7)]), fill="#fff5b8")
    elif action in (1, 3):
        side = -1 if action == 1 else 1
        draw.polygon(rotate([(side * 13, -3), (side * (24 + step % 7), 0),
                             (side * 13, 4)]), fill="#ffd48a")
    for side in (-1, 1):
        draw.line(rotate([(side * 10, 5), (side * 17, 14), (side * 22, 14)]),
                  fill=color, width=2)
    draw.polygon(rotate([(-14, 8), (-14, -7), (-7, -14), (7, -14), (14, -7), (14, 8)]),
                 fill="#253953", outline=color, width=2)
    draw.polygon(rotate([(-7, -7), (7, -7), (6, -2), (-6, -2)]), fill=color)


def burst(draw, x, y, seconds):
    rng = random.Random(163)
    progress = min(1.0, max(0, seconds / 1.25))
    if progress == 1:
        return
    radius = 12 + 62 * progress
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 outline="#d77d60", width=max(1, int(5 * (1 - progress))))
    for _ in range(36):
        angle = rng.uniform(0, math.tau)
        length = rng.uniform(15, 100) * (0.12 + progress)
        dx, dy = math.cos(angle), math.sin(angle)
        draw.line((x + dx * length * .8, y + dy * length * .8,
                   x + dx * length, y + dy * length),
                  fill=rng.choice(("#ffab61", "#f76357", "#fff4be")), width=2)


def panel(record, step, hz, color, playback_time):
    canvas = sky().copy()
    draw = ImageDraw.Draw(canvas)
    left, right, pad_y = record["pad"]
    scale = 20.4
    y_scale = 27.0

    def to_screen(x, y):
        return 22 + x * scale, 411 - (y - pad_y) * y_scale

    for level in (2, 5, 8, 11):
        _, y = to_screen(0, pad_y + level)
        draw.line((14, y, PANEL_W - 14, y), fill="#253751", width=1)
        label(draw, (16, y - 18), f"+{level}", 12, MUTED)
    terrain = [to_screen(x, y) for x, y in record["surface"]]
    draw.polygon([(0, 476), *terrain, (PANEL_W, 476), (PANEL_W, PANEL_H), (0, PANEL_H)],
                 fill="#283950")
    draw.line(terrain, fill="#647f9b", width=2)
    for depth in (13, 30, 52):
        draw.line([(x, y + depth + (i % 3) * 4) for i, (x, y) in enumerate(terrain)],
                  fill="#30465e", width=2)
    x1, py = to_screen(left, pad_y)
    x2, _ = to_screen(right, pad_y)
    draw.line((x1, py, x2, py), fill="#95e3bb", width=3)
    for x in (x1, x2):
        draw.line((x, py - 23, x, py), fill="#95e3bb", width=2)
        draw.polygon(((x, py - 23), (x + 12, py - 17), (x, py - 12)), fill="#95e3bb")
    label(draw, ((x1 + x2) / 2, py + 17), "LANDING PAD", 13, "#b5e9d0", True, "mt")

    frames = record["frames"]
    landed_step = len(frames) - 1
    frame_index = min(step, landed_step)
    pose = frames[frame_index]
    trail_points = frames[:frame_index + 1:3]
    trail = [to_screen(sample[0], sample[1]) for sample in trail_points]
    craft_x, craft_y = to_screen(pose[0], pose[1])
    draw.line([*trail, (craft_x, craft_y)], fill=color, width=2)
    stopped = step >= landed_step
    if stopped and record["outcome"] == "crash":
        burst(draw, craft_x, craft_y, playback_time - landed_step / hz)
        draw.polygon([(craft_x - 12, craft_y + 9), (craft_x, craft_y - 5),
                      (craft_x + 11, craft_y + 10)], fill="#654048", outline="#ce6868")
    elif record["outcome"] != "out_of_bounds" or not stopped:
        ship(draw, craft_x, craft_y, pose[2], color, 0 if stopped else pose[3], step)
    return canvas, pose, stopped


def flight_frame(results, time, lead):
    replay = results["replay"]
    hz = results["simulation_hz"]
    playback = max(0, time - lead) * .76
    step = int(playback * hz)
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    label(draw, (30, 17), "LUNARLANDER-V3 TRANSFER TEST", 16, "#86ddcf", True)
    label(draw, (27, 37), "MIRROR BURN", 57, TEXT, True)
    label(draw, (1411, 38), f"T+{playback:05.2f} s", 26, TEXT, True, "rt")
    label(draw, (1411, 80), f"Selected replay  /  Same seed {replay['seed']}", 17, MUTED, anchor="rt")
    for i, (key, (name, color)) in enumerate(NAMES.items()):
        x = 27 + i * 467
        trace = replay["policies"][key]
        image, pose, stopped = panel(trace, step, hz, color, playback)
        draw.rounded_rectangle((x, 116, x + PANEL_W, 724), radius=9, fill="#122036",
                               outline="#354c69")
        label(draw, (x + 15, 127), name, 24, color, True)
        frame.paste(image, (x, 170))
        status = OUTCOMES[trace["outcome"]] if stopped else ACTIONS[pose[3]]
        status_color = "#ffa092" if stopped and trace["outcome"] != "landed" else color
        label(draw, (x + 15, 676), status, 23, status_color, True)
        label(draw, (x + PANEL_W - 13, 683), f"REWARD {pose[4]:+.0f}", 17, MUTED, anchor="rt")
    label(draw, (29, 752), "Same start. Each model flies using its own thruster commands.", 21, TEXT, True)
    label(draw, (29, 781), "Terrain, pose, trajectory and outcome come from Box2D. View is schematic.",
          16, MUTED)
    return frame


def summary_frame(results):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    label(draw, (58, 48), "PAIRED ROLLOUTS", 21, "#86ddcf", True)
    label(draw, (53, 83), "Who actually lands?", 65, TEXT, True)
    label(draw, (58, 179), "40 matched LunarLander-v3 seeds per policy", 27, MUTED)
    draw.line((58, 237, 1380, 237), fill="#354c69", width=2)
    for i, (key, (name, color)) in enumerate(NAMES.items()):
        y = 281 + i * 104
        record = results["summary"][key]
        label(draw, (58, y + 6), name, 31, color, True)
        draw.rounded_rectangle((485, y + 14, 1083, y + 38), radius=12, fill="#23344c")
        landings, total = record["landings"], record["flights"]
        if landings:
            draw.rounded_rectangle((485, y + 14, 485 + 598 * landings / total, y + 38),
                                   radius=12, fill=color)
        label(draw, (1161, y), f"{landings} / {total}", 36, color, True)
    draw.line((58, 599, 1380, 599), fill="#354c69", width=2)
    label(draw, (58, 637), "Reflection forces consistent left–right scores.", 31, TEXT, True)
    label(draw, (58, 697), "The public-data classifier and the closed-loop flight test measure different outcomes.",
          22, MUTED)
    extra = results["summary"]["rbf_score_average"]
    label(draw, (58, 746), f"Classical RBF with score averaging also landed {extra['landings']}/{extra['flights']}.",
          18, MUTED)
    return frame


def soundtrack(path, results, seconds, lead):
    rate = 48000
    t = np.arange(int(seconds * rate)) / rate
    envelope = np.minimum(1, np.minimum(t, seconds - t))
    signal = envelope * (0.031 * np.sin(2 * np.pi * 49 * t)
                         + .017 * np.sin(2 * np.pi * 73.4 * t + np.sin(.9 * t)))
    rng = np.random.default_rng(72)
    for record in results["replay"]["policies"].values():
        instant = lead + record["steps"] / results["simulation_hz"] / .76
        elapsed = t - instant
        active = (elapsed >= 0) & (elapsed < .8)
        time = elapsed[active]
        pulse = np.exp(-time * 6) * np.minimum(1, time * 100)
        if record["outcome"] == "crash":
            signal[active] += pulse * (.23 * np.sin(2 * np.pi * 63 * time)
                                      + .075 * rng.standard_normal(len(time)))
        elif record["outcome"] == "landed":
            signal[active] += pulse * .087 * np.sin(2 * np.pi * 523.25 * time)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(signal, -.9, .9) * 32767).astype("<i2").tobytes())


def render_video(results, destination, ffmpeg="ffmpeg"):
    lead = 1.6
    last = max(row["steps"] for row in results["replay"]["policies"].values())
    flight_end = lead + last / results["simulation_hz"] / .76 + 2.3
    frame_count = math.ceil((flight_end + 5.6) * FPS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = summary_frame(results).tobytes()
    with tempfile.TemporaryDirectory() as directory:
        sound = Path(directory) / "sound.wav"
        soundtrack(sound, results, frame_count / FPS, lead)
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
                   "-i", "pipe:0", "-i", str(sound), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-crf", "17", "-c:a", "aac", "-movflags", "+faststart", str(destination)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(frame_count):
                t = i / FPS
                encoder.stdin.write(flight_frame(results, t, lead).tobytes() if t < flight_end else summary)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the LunarLander replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    render_video(json.loads(args.results.read_text(encoding="utf-8"))["rollouts"],
                 args.video, args.ffmpeg)


if __name__ == "__main__":
    main()
