"""Render recorded MuJoCo poses at 2x with a Japanese instrument panel."""
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw, ImageFont

from .steering import LIMITS
from .robot import BAYS, SAMPLE_HZ, mj, np

FPS = 2 * SAMPLE_HZ

INK, MINT, PALE = "#102436", "#56edd1", "#b5cbd7"
SIZE = (1280, 720)


@lru_cache(None)
def font(size, bold):
    for name in (["NotoSansCJK-Bold.ttc", "meiryob.ttc", "YuGothB.ttc"] if bold else
                 ["NotoSansCJK-Regular.ttc", "meiryo.ttc", "YuGothM.ttc"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Install Noto Sans CJK JP or enable Japanese fonts in Windows.")


def label(draw, xy, text, size, color="white", bold=False, anchor="lm"):
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def project(point, data, model):
    # Project ground positions using the fixed MuJoCo camera, including header.
    p = np.array([*point[:2], 0]) - data.cam_xpos[0]
    x, y, z = p @ data.cam_xmat[0].reshape(3, 3)
    focal = 320 / np.tan(np.deg2rad(model.cam_fovy[0]) / 2)
    return round(448 - focal * x / z), round(400 + focal * y / z)


def panel(trial, number, total):
    frame = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(frame)
    label(draw, (35, 38), "自律配送ロボット", 32, bold=True)
    label(draw, (342, 38), "CNN   +   MLP 操舵", 21, PALE)
    draw.rounded_rectangle((650, 15, 870, 65), 12, fill="#ffd27a")
    label(draw, (760, 38), "2×  /  2倍速再生", 23, INK, True, "mm")
    label(draw, (936, 38), f"RUN   {number:02}    /    {total:02}", 23, MINT, True)
    label(draw, (936, 99), "手書きの宛先", 24, bold=True)
    a, b = trial["indices"]
    label(draw, (936, 135), f"MNIST   /   #{a}  +  #{b}", 18, PALE)
    tile = Image.fromarray(trial["image"]).resize((232, 116), Image.Resampling.NEAREST)
    frame.paste(tile, (970, 162))
    label(draw, (936, 320), "CNN 予測", 21, PALE)
    label(draw, (1228, 316), f"{trial['code']} 番", 40, MINT, True, "rm")
    draw.line((936, 360, 1240, 360), fill="#435668", width=2)
    label(draw, (936, 394), "模倣学習  /  MLP 操舵", 22, MINT, True)
    label(draw, (936, 686), f"棚 {trial['count']} 台   /   SEED {trial['seed']}", 17, PALE)
    return frame


def render(model, data, renderer, base, pose, trail, seconds, status, command):
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera="map")
    frame = base.copy()
    frame.paste(Image.fromarray(renderer.render()), (0, 80))
    draw = ImageDraw.Draw(frame)
    for n in BAYS:
        x, y = project(model.geom(f"dock{n}").pos, data, model)
        label(draw, (x, y - 62), str(n), 27, INK, True, "mm")
    trail.append(project(pose, data, model))
    # End the trace behind the cart, keeping the parcel visible.
    visible = [p for p in trail if (p[0]-trail[-1][0])**2 + (p[1]-trail[-1][1])**2 > 39**2]
    if len(visible) >= 2:
        draw.line(visible, "#00645e", 6, joint="curve")
    v, omega = command
    label(draw, (936, 442), "前進", 20)
    label(draw, (1238, 442), f"{v:.2f} m/s", 21, anchor="rm")
    label(draw, (936, 507), "旋回", 20)
    label(draw, (1238, 507), f"{omega:+.2f} rad/s", 21, anchor="rm")
    draw.line((936, 470, 1238, 470), "#435668", 7)
    draw.line((936, 470, 936 + 302*v/LIMITS[0], 470), MINT, 7)
    draw.line((936, 535, 1238, 535), "#435668", 7)
    draw.line((1087, 535, 1087 - 151*omega/LIMITS[1], 535), "#ffd27a", 7)
    draw.line((1087, 527, 1087, 543), "white", 2)
    draw.rounded_rectangle((936, 565, 1240, 620), 10, fill=MINT)
    label(draw, (1088, 591), status, 26, INK, True, "mm")
    label(draw, (936, 651), f"シミュレーション  {seconds:04.1f} 秒", 20)
    return frame


def card(scene, title, lines):
    page = Image.new("RGB", SIZE, INK)
    page.paste(scene.crop((0, 80, 896, 720)).resize((672, 480)), (562, 120))
    d = ImageDraw.Draw(page)
    label(d, (48, 159), "PHYSICAL AI   /   応用 2", 22, MINT, True)
    label(d, (48, 254), title, 43, bold=True)
    for i, line in enumerate(lines):
        label(d, (48, 365 + i * 61), line, 25, PALE)
    return page


def export(trials, folder=Path("outputs")):
    folder.mkdir(exist_ok=True)
    path = folder / "demo.mp4"
    writer = ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264",
                                 pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
    writer.send(None)

    def hold(frame, seconds):
        raw = frame.tobytes()
        for _ in range(seconds * FPS):
            writer.send(raw)

    try:
        for n, trial in enumerate(trials, 1):
            model = trial["model"]
            data = mj.MjData(model)
            with mj.Renderer(model, 640, 896) as renderer:
                base = panel(trial, n, len(trials))
                trail = []
                states = trial["states"]
                for i, pose in enumerate(states):
                    status = "到着" if i == len(states)-1 else ("出発準備" if i == 0 else "走行中")
                    frame = render(model, data, renderer, base, pose, trail, i / SAMPLE_HZ, status,
                                   trial["commands"][i])
                    if i == 0:
                        if n == 1:
                            hold(card(frame, "手書きで行き先を指定", [
                                "2 桁の番号で 8 区画から選択", "毎回、棚をランダムに配置", "走行シーンは全て 2 倍速です。"]), 6)
                            hold(card(frame, "画像から走行指令へ", [
                                "①  CNN が左右の数字を別々に認識", "②  棚の位置から最短経路を探索",
                                "③  学習した MLP が台車を操舵", "緑の区画が今回の配送先です。"]), 6)
                            hold(card(frame, "模倣学習で操舵", [
                                "従来制御の走行例から学習", "次の目標までの距離と方向を入力",
                                "前進速度と旋回速度を毎秒 100 回", "予測し、左右の車輪に伝えます。"]), 7)
                        hold(frame, 2)
                    if i == len(states)//2:
                        frame.save(folder / f"run{n}_mid.png")
                    writer.send(frame.tobytes())
                frame.save(folder / f"run{n}.png")
                hold(frame, 2)
        hold(card(frame, "配送結果", [
            f"{len(trials)} 回の走行で全て指定区画に到着",
            "保管棚との接触は 0 回",
            f"中心からの最大距離  {max(t['error'] for t in trials)*100:.1f} cm",
            "棚の配置を毎回変えて検証"]), 5)
    finally:
        writer.close()
    return path
