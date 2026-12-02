import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

# Turns Blender's rendered frames (blender_render.py) into an mp4 with the same caption style as record_video.py:
# who flies, the truck's speed and the time, and the result on the held last frame.

HOLD_SECONDS = 1.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode Blender frames of a logged episode into an mp4.")
    parser.add_argument("--poses", type=Path, required=True, help="the log_poses.py JSON the frames were rendered from")
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--label", required=True, help="e.g. 'PPO (run 14)'")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def caption(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 44), fill=(20, 20, 20))
    draw.text((16, 12), text, fill=(240, 240, 240), font_size=22)
    return np.asarray(image)


def main() -> None:
    args = parse_args()
    data = json.loads(args.poses.read_text())
    frames = sorted(args.frames_dir.glob("frame_*.png"))
    if len(frames) != len(data["frames"]):
        raise SystemExit(f"{len(frames)} rendered frames, {len(data['frames'])} in the poses file")
    result = data["outcome"]
    if data["touchdown_speed"] is not None:
        result += f"   touchdown {data['touchdown_speed']:.2f} m/s   {data['touchdown_offset'] * 100:.1f} cm from the centre"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=data["fps"], codec="libx264", quality=9) as video:
        for path, pose in zip(frames, data["frames"]):
            text = f"{args.label}   seed {data['seed']}   truck {pose['pad_speed'] * 3.6:.0f} km/h   t = {pose['t']:4.1f} s"
            video.append_data(caption(imageio.imread(path)[:, :, :3], text))
        last = caption(imageio.imread(frames[-1])[:, :, :3], f"{args.label}   seed {data['seed']}   {result}")
        for _ in range(int(HOLD_SECONDS * data["fps"])):
            video.append_data(last)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
