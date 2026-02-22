#!/usr/bin/env python3
"""
Audio Waveform Visualizer — v2
• Amplified waveform (louder visual presence)
• Smooth cubic-spline curves (scipy) with downsampled control points
• Exact audio/video length sync — FFmpeg muxes the original audio track
  into the final MP4 so they always play together perfectly.

Requirements:
    pip install librosa numpy matplotlib scipy
    FFmpeg must be installed and on PATH  (brew install ffmpeg / apt install ffmpeg)

Usage:
    python audio_visualizer.py input.mp3 [output.mp4]
"""

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.interpolate import make_interp_spline
import subprocess
import sys
import os
import tempfile


# ─────────────────────────────────────────────────────────────────────────────
# Helper: smooth a waveform chunk via cubic spline interpolation
# ─────────────────────────────────────────────────────────────────────────────
def smooth_wave(chunk: np.ndarray, n_control: int = 80) -> np.ndarray:
    """Return a smoothed version of `chunk` using cubic spline on n_control points."""
    n = len(chunk)
    if n < 4:
        return chunk
    # Pick evenly-spaced control points
    idx = np.linspace(0, n - 1, n_control, dtype=int)
    x_ctrl = idx.astype(float)
    y_ctrl = chunk[idx]
    # Fit cubic spline and evaluate on full x grid
    spline = make_interp_spline(x_ctrl, y_ctrl, k=3)
    x_full = np.arange(n, dtype=float)
    return np.clip(spline(x_full), -1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Main visualizer
# ─────────────────────────────────────────────────────────────────────────────
def create_audio_visualizer(
        audio_path: str,
        output_path: str = "visualizer_output.mp4",
        fps: int = 30,
        window_duration: float = 0.12,  # seconds of audio visible per frame
        width: int = 1280,
        height: int = 720,
        bg_color: str = "#0a0a0a",
        wave_color: str = "#00ffcc",
        mirror: bool = True,
        amplitude_boost: float = 2.5,  # multiply waveform height (visually louder)
        smooth_points: int = 80,  # cubic-spline control points (higher = smoother)
):
    print(f"Loading audio: {audio_path}")
    y, sr = librosa.load(audio_path, sr=None, mono=True)

    # ── Amplify waveform for visual impact ───────────────────────────────────
    y_vis = np.clip(y * amplitude_boost, -1.0, 1.0)

    total_duration = len(y) / sr
    # Exact frame count that matches audio length
    total_frames = round(total_duration * fps)

    samples_per_frame = len(y) / total_frames  # floating-point for accuracy
    window_samples = int(sr * window_duration)

    print(f"  Sample rate  : {sr} Hz")
    print(f"  Duration     : {total_duration:.4f} s")
    print(f"  Total frames : {total_frames}  (exact for {fps} fps)")

    # ── Figure / axes ────────────────────────────────────────────────────────
    dpi = 100
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    ax.set_xlim(0, window_samples - 1)
    ax.set_ylim(-1.1, 1.1)
    ax.axis("off")
    plt.tight_layout(pad=0)

    x = np.arange(window_samples, dtype=float)

    # Glow (wide, very transparent)
    (line_glow,) = ax.plot(x, np.zeros(window_samples),
                           color=wave_color, lw=10, alpha=0.06, solid_capstyle="round")
    # Main wave
    (line,) = ax.plot(x, np.zeros(window_samples),
                      color=wave_color, lw=2.0, alpha=0.95, solid_capstyle="round")
    # Mirror
    if mirror:
        (line_mirror,) = ax.plot(x, np.zeros(window_samples),
                                 color=wave_color, lw=2.0, alpha=0.40, solid_capstyle="round")

    # Progress bar
    progress_bar = ax.axhline(y=-1.05, xmin=0, xmax=0,
                              color=wave_color, lw=2, alpha=0.55)

    # Time label
    time_text = ax.text(
        0.98, 0.97, "0:00",
        transform=ax.transAxes, color=wave_color,
        fontsize=12, ha="right", va="top",
        fontfamily="monospace", alpha=0.7,
    )

    # ── Per-frame update ─────────────────────────────────────────────────────
    def update(frame):
        # Use floating-point sample position for exact timing
        center = int(frame * samples_per_frame)
        half = window_samples // 2
        s = max(0, center - half)
        e = s + window_samples
        if e > len(y_vis):
            s = max(0, len(y_vis) - window_samples)
            e = len(y_vis)

        chunk = y_vis[s:e]
        if len(chunk) < window_samples:
            chunk = np.pad(chunk, (0, window_samples - len(chunk)))

        # Smooth the chunk with cubic spline
        smoothed = smooth_wave(chunk, n_control=smooth_points)

        line.set_ydata(smoothed)
        line_glow.set_ydata(smoothed)
        if mirror:
            line_mirror.set_ydata(-smoothed)

        progress = frame / max(total_frames - 1, 1)
        progress_bar.set_xdata([0, progress * (window_samples - 1)])

        elapsed = frame / fps
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        time_text.set_text(f"{mins}:{secs:02d}")

        artists = [line, line_glow, progress_bar, time_text]
        if mirror:
            artists.append(line_mirror)
        return artists

    # ── Render video-only to a temp file ─────────────────────────────────────
    tmp_video = tempfile.mktemp(suffix="_noaudio.mp4")
    print("Rendering video frames …")

    ani = animation.FuncAnimation(
        fig, update, frames=total_frames,
        interval=1000 / fps, blit=True,
    )
    writer = animation.FFMpegWriter(
        fps=fps, bitrate=4000,
        extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast"],
    )
    ani.save(tmp_video, writer=writer, dpi=dpi)
    plt.close(fig)
    print(f"  Video (no audio) saved: {tmp_video}")

    # ── Mux original audio into video with FFmpeg ─────────────────────────────
    # -shortest ensures both streams end at the shorter one (they should match)
    print("Muxing audio into video …")
    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_video,  # video stream
        "-i", audio_path,  # original audio (keeps quality)
        "-c:v", "copy",  # no re-encode of video
        "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",  # trim to exact shorter length (safety net)
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("FFmpeg error:\n", result.stderr)
        sys.exit(1)

    os.remove(tmp_video)
    print(f"\n✅  Done!  Output: {output_path}")
    print(f"   Audio duration : {total_duration:.4f} s")
    print(f"   Video duration : {total_frames / fps:.4f} s  ({total_frames} frames @ {fps} fps)")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python audio_visualizer_generate_wave_from_audio.py <input.mp3> [output.mp4]")
        print("\nExample:")
        print("  python audio_visualizer_generate_wave_from_audio.py my_song.mp3 visualizer.mp4")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "visualizer_output.mp4"

    if not os.path.isfile(input_file):
        print(f"Error: file not found – {input_file}")
        sys.exit(1)

    create_audio_visualizer(
        audio_path=input_file,
        output_path=output_file,
        fps=30,
        window_duration=0.12,  # visible audio window per frame (seconds)
        bg_color="#0a0a0a",
        wave_color="#00ffcc",
        mirror=True,
        amplitude_boost=2.5,  # 1.0 = raw, 2.5 = 2.5x taller waves
        smooth_points=80,  # spline control points; higher = smoother
    )
