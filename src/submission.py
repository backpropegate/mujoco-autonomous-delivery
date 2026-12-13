"""Append the six fleet runs to the full single-cart video and prepare report figures."""
import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ffmpeg

from .video import FPS


def encode(*args):
    subprocess.run([ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-y", *args], check=True)


def combine(folder=Path("outputs")):
    """Use the existing renders. Never cut a drive or exceed the three-minute limit."""
    single = folder / "single_delivery.mp4"
    fleet = folder / "fleet_delivery.mp4"
    with (folder / "fleet_delivery.csv").open(encoding="utf-8") as fp:
        runs = list(csv.DictReader(fp))
    first, _ = ffmpeg.count_frames_and_secs(str(single))
    second, _ = ffmpeg.count_frames_and_secs(str(fleet))
    starts = [round(float(row["start_s"]) * FPS) for row in runs]
    total = first + second - len(starts)*FPS
    if not 60*FPS <= total < 180*FPS:
        raise ValueError("Submission duration outside [60, 180) seconds. Check the preset runs.")

    # Each fleet run begins with two seconds of its stationary start pose.
    skip = "+".join(f"between(n,{n},{n+FPS-1})" for n in starts)
    target = folder / "demo.mp4"
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        encode("-i", fleet, "-vf", f"select='not({skip})',setpts=N/({FPS}*TB)",
               "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", work/"fleet.mp4")

        # Copy the original video stream without changing any frame.
        (work/"clips.txt").write_text("file '../single_delivery.mp4'\nfile 'fleet.mp4'\n")
        encode("-f", "concat", "-safe", "0", "-i", work/"clips.txt",
               "-c", "copy", "-movflags", "+faststart", work/"demo.mp4")
        frames, duration = ffmpeg.count_frames_and_secs(str(work/"demo.mp4"))
        if frames != total or abs(duration - total/FPS) > .05 or duration >= 180:
            raise ValueError(f"Unexpected output: {frames} frames, {duration} seconds")

        # Compare the contact pose with the coordinated run at the same log sample.
        trio = [row for row in runs if row["robots"] == "3"]
        offset = 2*FPS + math.ceil(float(trio[0]["seconds"])*FPS/2) - 1
        for row in trio:
            name = "coordinated" if row["coordinated"] == "True" else "independent"
            index = round(float(row["start_s"])*FPS) + offset
            encode("-i", fleet, "-vf", f"select='eq(n,{index})'", "-frames:v", "1",
                   folder/f"trio_{name}.png")
        (work/"demo.mp4").replace(target)
    print(f"{target}: {duration:.2f} s, fleet begins at {first/FPS:.2f} s")
    return target


if __name__ == "__main__":
    combine()
