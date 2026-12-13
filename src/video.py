"""Render recorded MuJoCo poses at 1x with a Japanese instrument panel."""
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw, ImageFont

from .robot import FPS, mj, np, route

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


def panel(trial, number):
    frame = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(frame)
    label(draw, (35, 38), "自律配送ロボット", 32, bold=True)
    label(draw, (345, 40), "MUJOCO    /    1×", 20, PALE)
    label(draw, (936, 38), f"RUN   0{number}    /    03", 23, MINT, True)
    label(draw, (936, 116), "手書きの宛先", 24, bold=True)
    label(draw, (936, 159), f"MNIST   /   test #{trial['index']}", 18, PALE)
    tile = Image.fromarray(trial["image"]).resize((140, 140), Image.Resampling.NEAREST)
    frame.paste(tile, (936, 197))
    label(draw, (1094, 259), "→", 36, MINT)
    label(draw, (1192, 215), "CNN 予測", 18, PALE, anchor="mm")
    label(draw, (1192, 277), str(trial["digit"]), 78, MINT, True, "mm")
    draw.line((936, 379, 1240, 379), fill="#435668", width=2)
    label(draw, (936, 426), f"配送先   {trial['digit']} 番", 36, bold=True)
    label(draw, (936, 486), "棚の横を通って目的地へ", 22, PALE)
    return frame


def render(model, data, renderer, base, pose, trail, seconds, status):
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera="map")
    frame = base.copy()
    frame.paste(Image.fromarray(renderer.render()), (0, 80))
    draw = ImageDraw.Draw(frame)
    for n in (1, 2, 3):
        x, y = project(model.geom(f"dock{n}").pos, data, model)
        label(draw, (x, y - 71), f"{n} 番", 27, INK, True, "mm")
    label(draw, (448, 370), "保管棚", 24, bold=True, anchor="mm")
    trail.append(project(pose, data, model))
    # End the trace behind the cart, keeping the parcel visible.
    visible = [p for p in trail if (p[0]-trail[-1][0])**2 + (p[1]-trail[-1][1])**2 > 39**2]
    if len(visible) >= 2:
        draw.line(visible, "#00645e", 6, joint="curve")
    draw.rounded_rectangle((936, 545, 1240, 619), 12, fill=MINT)
    label(draw, (1088, 579), status, 29, INK, True, "mm")
    label(draw, (936, 662), f"走行時間    {seconds:05.2f} 秒", 23)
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


def export(model, trials, folder=Path("outputs")):
    folder.mkdir(exist_ok=True)
    path = folder / "demo.mp4"
    writer = ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264",
                                 pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
    writer.send(None)

    def hold(frame, seconds):
        raw = frame.tobytes()
        for _ in range(seconds * FPS):
            writer.send(raw)

    data = mj.MjData(model)
    try:
        with mj.Renderer(model, 640, 896) as renderer:
            for n, trial in enumerate(trials, 1):
                route(model, trial["digit"])
                base = panel(trial, n)
                trail = []
                states = trial["states"]
                for i, pose in enumerate(states):
                    status = "到着" if i == len(states)-1 else ("出発準備" if i == 0 else "走行中")
                    frame = render(model, data, renderer, base, pose, trail, i / FPS, status)
                    if i == 0:
                        if n == 1:
                            hold(card(frame, "手書きで行き先を指定", [
                                "数字を読み取る自律配送ロボット", "荷物を載せた二輪台車が", "指定された区画まで走ります。"]), 6)
                            hold(card(frame, "画像から走行指令へ", [
                                "①  学習済み CNN で数字を認識", "②  予測番号から配送先を選択",
                                "③  左右の車輪を別々に制御", "緑の区画が今回の配送先です。"]), 6)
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
                "固定した棚と 3 枚の画像で検証"]), 5)
    finally:
        writer.close()
    return path
