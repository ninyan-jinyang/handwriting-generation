"""Replays a trajectory point by point in predicted order, honouring pen-up pauses."""
import numpy as np

from ..rendering.conventional_renderer import Canvas, dabs, layout

MAX_FRAMES = 3000


def frames(traj, brush, px=80, fps=30, speed=1.0, hold_ms=800.0, **canvas_args):
    if speed <= 0 or fps <= 0:
        raise SystemExit("--speed and --fps must be positive")
    w, h, strokes = layout(traj, px)
    w, h = w + w % 2, h + h % 2                              # MP4 needs even sizes
    canvas = Canvas(w, h, brush, **canvas_args)
    events = [dabs(s, brush, px) for s in strokes]
    total = max(e[-1, 2] for e in events)
    step = 1000.0 * speed / fps
    if total / step > MAX_FRAMES:
        raise SystemExit(f"Over {MAX_FRAMES} frames; raise --speed or lower --fps")
    k, j = 0, 0
    for now in np.append(np.arange(0, total, step), total):
        while k < len(events) and events[k][j, 2] <= now:
            x, y, _, r, f = events[k][j]
            canvas.dab(x, y, r, f)
            j += 1
            if j == len(events[k]):
                canvas.commit()
                k, j = k + 1, 0
        yield canvas.image()
    last = canvas.image()
    for _ in range(int(hold_ms / 1000 * fps)):
        yield last


def save(path, frame_iter, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gif":
        imgs = list(frame_iter)
        step = max(1, int(np.ceil(fps / 50)))                # GIF cannot exceed 50 fps
        imgs = imgs[::step] + ([] if (len(imgs) - 1) % step == 0 else [imgs[-1]])
        # GIF delays are whole centiseconds: accumulate to avoid speed drift
        ticks = np.round(np.arange(len(imgs) + 1) * step * 100 / fps).astype(int)
        imgs[0].save(path, save_all=True, append_images=imgs[1:], loop=0,
                     duration=(np.diff(ticks) * 10).tolist())
    elif path.suffix.lower() == ".mp4":
        import imageio_ffmpeg

        first = next(frame_iter)
        writer = imageio_ffmpeg.write_frames(str(path), first.size, fps=fps, macro_block_size=2)
        writer.send(None)
        writer.send(first.tobytes())
        for im in frame_iter:
            writer.send(im.tobytes())
        writer.close()
    else:
        raise SystemExit("--output must end in .gif or .mp4")
