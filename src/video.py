"""Render recorded MuJoCo poses at 2x with a Japanese instrument panel."""
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw, ImageFont

from . import evaluate, scenarios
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


def aisle_frames(replay, split):
    """Track the cart along +Y. Draw distance ticks in world coordinates."""
    model, states, outcome = replay
    model.cam_quat[0] = [2**-.5, 0, 0, 2**-.5]
    model.cam_pos[0] = [0, 0, 4.3]
    data = mj.MjData(model)
    height, width = 296, 896
    scale = (height/2) / (model.cam_pos[0, 2] * np.tan(np.deg2rad(model.cam_fovy[0]/2)))
    with mj.Renderer(model, height, width) as renderer:
        for i, pose in enumerate(states):
            model.cam_pos[0, 1] = pose[1]
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera="map")
            row = Image.new("RGB", (1280, height), INK)
            row.paste(Image.fromarray(renderer.render()))
            draw = ImageDraw.Draw(row)
            distance = pose[1] - states[0, 1]
            for metre in range(16):
                x = width/2 + (metre-distance)*scale
                if 22 < x < width-22:
                    label(draw, (x, 22), f"{metre} m", 18, INK, True, "mm")
            path = [(width/2 + (y-pose[1])*scale, height/2 + x*scale)
                    for x, y in states[:i, :2] if .32 < pose[1]-y < 5]
            if len(path) > 1:
                draw.line(path, "#00635a", 5)
            label(draw, (930, 33), "B    3.75 m ごとに経由点" if split else "A    ゴールを直接指定",
                  24, MINT if split else PALE, True)
            status = outcome if i == len(states)-1 else "走行中"
            accent = "#ff9987" if status == "棚に接触" else MINT
            label(draw, (930, 92), f"{distance:.1f} / 15 m", 26, bold=True)
            label(draw, (1240, 92), status, 24, accent, True, "rm")
            draw.line((933, 145, 1238, 145), "#455e70", 6)
            end = 933 + 305*distance/15
            draw.line((933, 145, end, 145), accent, 6)
            if split:
                for j in range(1, 4):
                    x = 933 + 305*j/4
                    draw.ellipse((x-6, 139, x+6, 151), fill="#ffd27a")
            draw.ellipse((end-7, 138, end+7, 152), fill="white")
            label(draw, (930, 200), "中心線からのずれ", 21, PALE)
            label(draw, (1240, 200), f"{abs(pose[0])*100:.1f} cm", 23, anchor="rm")
            label(draw, (930, 253), f"シミュレーション   {i/SAMPLE_HZ:.1f} 秒", 20, PALE)
            yield row


def comparison_frames(replays):
    # Hold the last pose of a finished run while the other continues.
    top = aisle_frames(replays["direct"], False)
    bottom = aisle_frames(replays["split"], True)
    a = b = None
    for _ in range(max(len(r[1]) for r in replays.values())):
        a, b = next(top, a), next(bottom, b)
        frame = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(frame)
        label(draw, (32, 43), "同じ MLP で 15 m の通路を走る", 32, bold=True)
        label(draw, (595, 43), "通路幅 1.04 m   /   経由点の効果", 22, PALE)
        draw.rounded_rectangle((1030, 20, 1245, 67), 12, fill="#ffd27a")
        label(draw, (1137, 42), "2×  /  2倍速再生", 22, INK, True, "mm")
        frame.paste(a, (0, 90))
        frame.paste(b, (0, 404))
        draw.line((915, 394, 1245, 394), "#455e70", 2)
        yield frame


def result_card(trials, summary):
    page = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(page)
    label(d, (65, 78), "PHYSICAL AI    /    実験結果", 23, MINT, True)
    label(d, (65, 164), f"手書き伝票の配送   {len(trials)} 回すべて成功", 41, bold=True)
    label(d, (65, 246), "直線通路の追加試験   /   12.5 〜 15 m の 6 条件で到着した回数", 27, PALE)
    for x, text in [(248, "操舵方式"), (640, "ゴールを直接指定"), (1020, "経由点の間隔 4 m 以下")]:
        label(d, (x, 352), text, 25, PALE, True, "mm")
    for y, name, title in [(437, "expert", "従来制御"), (536, "MLP", "模倣学習  /  MLP")]:
        d.line((65, y-49, 1215, y-49), "#435668", 2)
        label(d, (248, y), title, 27, bold=True, anchor="mm")
        for x, mode in [(640, "direct"), (1020, "split")]:
            r = summary[f"{name}_{mode}"]
            label(d, (x, y), f"{r['success']} / {r['trials']}", 38,
                  MINT if mode == "split" else "white", True, "mm")
    label(d, (65, 644), "MLP の重みは共通です。経路上の目標点の間隔だけを変えました。", 25, MINT, True)
    return page


def export(trials, folder=Path("outputs"), *, pilot):
    cases = scenarios.aisle_cases()
    replays, rows = {}, []
    for case in cases:
        results, _ = evaluate.run(case, pilot, replays if case == cases[-1] else None)
        rows.extend(results)
    if len(replays) != 2:
        raise RuntimeError("Incomplete 15 m comparison")

    folder.mkdir(exist_ok=True)
    path = folder / "single_delivery.mp4"
    writer = ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264",
                                 pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
    writer.send(None)

    def hold(frame, seconds):
        raw = frame.tobytes()
        for _ in range(round(seconds * FPS)):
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
                                "CNN が 2 桁の伝票を読み取ります。", "緑は 8 区画から選んだ配送先です。",
                                "棚の位置から最短経路を探索します。", "走行シーンは全て 2 倍速です。"]), 6)
                            hold(card(frame, "模倣学習で操舵", [
                                "従来制御の走行例から学んだ MLP が", "次の経由点までの距離と方向から",
                                "前進速度と旋回速度を毎秒 100 回", "予測します。経由点の間隔は 4 m 以下。"]), 7)
                        hold(frame, .75)
                    if i == len(states)//2:
                        frame.save(folder / f"run{n}_mid.png")
                    writer.send(frame.tobytes())
                frame.save(folder / f"run{n}.png")
                hold(frame, 1)
        for i, frame in enumerate(comparison_frames(replays)):
            if i == 0:
                hold(frame, 2)
            writer.send(frame.tobytes())
        hold(frame, 2)
        hold(result_card(trials, evaluate.summarize(rows)), 8)
    finally:
        writer.close()
    return path
