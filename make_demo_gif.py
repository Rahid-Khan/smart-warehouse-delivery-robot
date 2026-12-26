"""
Stage 5 - Save the demonstration animation (GIF).

Runs the saved best model greedily, records at least three successful
deliveries, and appends one failure episode if one occurs while searching
(the brief asks to include a failure if any occurs - honest reporting).
Each delivery is a fresh episode with new random pickup/drop cells, exactly
like the live demo.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("MPLBACKEND", "Agg")

import imageio.v2 as imageio
import keras
import numpy as np
from PIL import Image, ImageDraw

from warehouse_env import LargeWarehouseEnv, enhanced_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model.keras")
GIF_PATH = os.path.join(os.path.dirname(__file__), "demo", "demo.gif")


def record_episode(model, env, seed: int, label: str):
    obs, info = env.reset(seed=seed)
    frames = [env.render()]
    done = False
    while not done:
        state = enhanced_features(obs, env)
        action = int(np.argmax(np.asarray(model(state[None, :], training=False))[0]))
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        done = terminated or truncated
    # Hold the final frame so the outcome is readable, with a caption banner.
    outcome = "DELIVERED" if info["delivered"] else f"FAILED: {info['event']}"
    caption = (f"{label} | pickup {info['pickup']} -> drop {info['drop']} | "
               f"{outcome} in {info['steps']} steps, "
               f"{info['collisions']} collisions")
    frames = [add_caption(f, caption) for f in frames]
    frames += [frames[-1]] * 6
    return frames, info["delivered"], caption


def add_caption(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    banner = Image.new("RGB", (img.width, 30), (33, 33, 33))
    draw = ImageDraw.Draw(banner)
    draw.text((8, 8), text, fill=(255, 255, 255))
    out = Image.new("RGB", (img.width, img.height + 30), (255, 255, 255))
    out.paste(banner, (0, 0))
    out.paste(img, (0, 30))
    return np.asarray(out)


def main(model_path: str = MODEL_PATH, gif_path: str = GIF_PATH,
         deliveries_needed: int = 3, search_seeds=range(70_000, 70_200)):
    model = keras.models.load_model(model_path)
    env = LargeWarehouseEnv(layout_seed=336, render_mode="rgb_array")
    all_frames, captions = [], []
    deliveries, failure = 0, None
    for seed in search_seeds:
        if deliveries >= deliveries_needed and failure is not None:
            break
        frames, delivered, caption = record_episode(
            model, env, seed, f"Best model, episode seed {seed}")
        if delivered and deliveries < deliveries_needed:
            deliveries += 1
            all_frames += frames
            captions.append(caption)
            print(caption)
        elif not delivered and failure is None:
            failure = frames
            captions.append(caption)
            print(caption)
    if failure is not None:
        all_frames += failure
    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    imageio.mimsave(gif_path, all_frames, duration=0.28, loop=0)
    print(f"Saved {gif_path}: {deliveries} deliveries"
          + (", 1 failure" if failure else ", no failure found")
          + f", {len(all_frames)} frames")
    env.close()
    return captions


if __name__ == "__main__":
    main()
