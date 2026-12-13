"""Shared live and recorded fleet view using the original MuJoCo map camera."""
import base64
import csv
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw

from . import robot, steering
from .delivery import Delivery, PRESETS
from .video import FPS, INK, MINT, PALE, SIZE, card, label, project

GOLD = "#ffd27a"
RED = "#ff9987"
TRAILS = ("#00645e", "#984413", "#613aab", "#23568e")
STATES = dict(Driving="走行中", Yielding="待機中", Detour="迂回中",
              Held="一時停止", Arrived="到着")
RESULTS = dict(Running="走行中", Contact="接触・停止", Timeout="時間切れ", Complete="全車到着")


class DeliveryView:
    def __init__(self, fleet):
        self.f = fleet
        self.renderer = robot.mj.Renderer(fleet.model, 640, 896)
        self.trails = [[] for _ in fleet.jobs]

    def close(self):
        self.renderer.close()

    def frame(self, *, live=False):
        f = self.f
        frame = Image.new("RGB", SIZE, INK)
        self.renderer.update_scene(f.data, camera="map")
        frame.paste(Image.fromarray(self.renderer.render()), (0, 80))
        d = ImageDraw.Draw(frame)
        label(d, (35, 38), "自律配送ロボット", 32, bold=True)
        label(d, (342, 38), "CNN   +   MLP 操舵", 21, PALE)
        d.rounded_rectangle((650, 15, 870, 65), 12, fill=GOLD)
        label(d, (760, 38), "LIVE" if live else "2×  /  2倍速再生", 23, INK, True, "mm")
        mode = "協調あり" if f.coordinated else "協調なし"
        label(d, (925, 38), f"{len(f.jobs)} 台   /   {mode}", 24, MINT, True)
        for code in robot.BAYS:
            x, y = project(f.model.geom(f"dock{code}").pos, f.data, f.model)
            label(d, (x, y-62), str(code), 27, INK, True, "mm")

        positions = [project(p, f.data, f.model) for p in f.positions()]
        for xy, trail, color in zip(positions, self.trails, TRAILS):
            if not trail or xy != trail[-1]:
                trail.append(xy)
            # Break the line near every cart, including at path crossings.
            prev = None
            for x, y in trail:
                if any((x-a)**2 + (y-b)**2 < 39**2 for a, b in positions):
                    prev = None
                    continue
                if prev:
                    d.line((prev, (x, y)), fill=color, width=6)
                prev = (x, y)
        for i, (x, y) in enumerate(positions):
            badge(d, x-25, y-25, i)

        label(d, (925, 93), "手書きの宛先    /    CNN 予測", 20, PALE, True)
        height = 488 // len(f.jobs)
        for i, (job, order) in enumerate(zip(f.jobs, f.orders)):
            y = 119 + i*height
            d.line((925, y, 1251, y), fill="#435668", width=2)
            badge(d, 942, y+26, i)
            label(d, (973, y+26), f"#{order.indices[0]} + #{order.indices[1]}", 16, PALE)
            state = STATES[job.state] if f.tick or job.held else "出発準備"
            label(d, (1251, y+26), state, 19, GOLD if job.waiting else MINT, True, "rm")
            h = min(80, (height-65))
            tile = Image.fromarray(order.image).resize((2*h, h), Image.Resampling.NEAREST)
            frame.paste(tile, (926, y+48))
            label(d, (1250, y+47+h//2), f"{order.code} 番", 32, MINT, True, "rm")
            v, w = f.commands[i]
            if len(f.jobs) == 2:
                for offset, title, value in [(155, "前進", f"{v:.2f} m/s"),
                                             (204, "旋回", f"{w:+.2f} rad/s")]:
                    label(d, (925, y+offset), title, 19)
                    label(d, (1250, y+offset), value, 19, anchor="rm")
                    d.line((925, y+offset+20, 1250, y+offset+20), "#435668", 6)
                d.line((925, y+175, 925+325*v/steering.LIMITS[0], y+175), MINT, 6)
                d.line((1087, y+224, 1087-162*w/steering.LIMITS[1], y+224), GOLD, 6)
                d.line((1087, y+216, 1087, y+232), "white", 2)
            elif len(f.jobs) == 3:
                label(d, (925, y+142), f"{v:.2f} m/s     {w:+.2f} rad/s", 17, PALE)
        misread = f.evaluation()["misread_carts"] if f.result == "Complete" else ""
        accent = RED if misread or f.result in ("Contact", "Timeout") else MINT
        d.rounded_rectangle((925, 615, 1250, 664), 10, fill=accent)
        status = RESULTS[f.result] if f.tick else "出発準備"
        if misread:
            status = f"誤配送 {misread}"
        label(d, (1087, 638), f"{status}    {f.data.time:04.1f} 秒", 22, INK, True, "mm")
        label(d, (925, 691), f"棚 {len(f.racks)} 台   /   SEED {f.seed}", 17, PALE)
        return frame


def badge(draw, x, y, index):
    draw.ellipse((x-14, y-14, x+14, y+14), fill=TRAILS[index], outline="white", width=2)
    label(draw, (x, y-1), "ABCD"[index], 17, "white", True, "mm")


def save_replay(path, rows):
    """Offline, self-contained replay with chapter buttons for the paired runs."""
    buttons = []
    for row in rows:
        mode = "協調あり" if row["coordinated"] else "協調なし"
        buttons.append(f'<button data-start="{row["start_s"]}">{row["robots"]} 台 · {mode}</button>')
    video = base64.b64encode(path.read_bytes()).decode("ascii")
    html = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>自律配送ロボット · CNN + MLP</title>
<style>
body{background:#091927;color:white;max-width:1280px;margin:2% auto;font:16px system-ui}
video{display:block;width:100%}nav{display:flex;gap:8px;padding:14px;flex-wrap:wrap}
button{flex:1;white-space:nowrap;cursor:pointer;background:#16334a;border:0;color:white;
font:inherit;padding:10px;border-radius:6px}button:hover,button.active{background:#56edd1;color:#102436}
</style><video controls playsinline src="data:video/mp4;base64,VIDEO"></video>
<nav>BUTTONS</nav>
<script>
const player=document.querySelector('video'), buttons=[...document.querySelectorAll('button')];
for(const btn of buttons)btn.onclick=()=>{player.currentTime=+btn.dataset.start;player.play()};
player.ontimeupdate=()=>buttons.forEach((b,i)=>{
 b.classList.toggle('active',player.currentTime>=+b.dataset.start &&
  player.currentTime<+(buttons[i+1]?.dataset.start??player.duration-7))
});
</script></html>"""
    path.with_name("fleet_replay.html").write_text(
        html.replace("BUTTONS", "".join(buttons)).replace("VIDEO", video), encoding="utf-8")


def summary_lines(rows):
    lines = []
    for mode, title in ((False, "協調なし"), (True, "協調あり")):
        runs = [row for row in rows if row["coordinated"] == mode]
        arrivals = sum(row["result"] == "Complete" for row in runs)
        correct = sum(row["delivery_result"] == "Correct" for row in runs)
        lines.append(f"{title}　全車到着 {arrivals}/{len(runs)}　配送成功 {correct}/{len(runs)}")
    return lines + ["全車到着は CNN の予測先で判定。", "全車の宛先も正しければ配送成功。"]


def export(folder=Path("outputs"), *, pilot=None):
    folder.mkdir(exist_ok=True)
    path = folder/"fleet_delivery.mp4"
    if pilot is None:
        pilot = steering.load()
    writer = ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264",
                                 pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
    writer.send(None)
    rows = []
    frames = 0

    def hold(image, seconds):
        nonlocal frames
        frames += round(FPS*seconds)
        raw = image.tobytes()
        for _ in range(round(FPS*seconds)):
            writer.send(raw)

    try:
        for count in PRESETS:
            for coordinated in (False, True):
                f = Delivery(pilot, count, coordinated)
                view = DeliveryView(f)
                try:
                    image = view.frame()
                    if not rows:
                        hold(card(image, "複数台で自律配送", [
                            "CNN が各車の手書き伝票を認識", "緑の区画へ MLP が操舵します。",
                            "同じ条件で協調の有無を比較します。", "走行シーンは全て 2 倍速です。"]), 7)
                    start = frames / FPS
                    hold(image, 2)
                    while f.result == "Running":
                        f.advance()
                        image = view.frame()
                        writer.send(image.tobytes())
                        frames += 1
                    hold(image, 2)
                finally:
                    view.close()
                rows.append(dict(start_s=start, robots=count, seed=f.seed, coordinated=coordinated,
                                 **f.evaluation(), seconds=round(f.data.time, 3),
                                 yield_robot_s=round(sum(j.wait_s for j in f.jobs), 1)))
                print(rows[-1], flush=True)
        hold(card(image, "配送結果", summary_lines(rows)), 7)
    finally:
        writer.close()
    with (folder/"fleet_delivery.csv").open("w", newline="", encoding="utf-8") as fp:
        table = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    save_replay(path, rows)
    return path
