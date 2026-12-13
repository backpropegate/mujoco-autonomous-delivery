"""Local fleet controls and offline experiments. Run python -m src.fleet_lab --help."""
import argparse
import base64
import csv
import json
import io
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from . import delivery_video, steering
from .delivery import Delivery, PRESETS
from .fleet import CASES, COLOURS, DT, RACKS, Fleet

OUT = Path("outputs")


def snapshot(fleet):
    robots = []
    for cart, job in zip(fleet.carts, fleet.jobs):
        yaw = math.degrees(math.atan2(cart.xmat[1], cart.xmat[4]))
        robots.append(dict(x=round(cart.xpos[0], 4), y=round(cart.xpos[1], 4),
                           angle=round(yaw, 1), state=job.state, goal=job.goal,
                           path=job.path.copy(), wait=round(job.wait_s, 1), turns=job.reroutes))
    return dict(time=round(fleet.data.time, 3), result=fleet.result, robots=robots,
                minimum=round(fleet.minimum, 3) if fleet.tick else None,
                shuttle=round(fleet.data.mocap_pos[0, 0], 3) if fleet.speed else None)


def page(replays=None):
    config = dict(cases=list(CASES), racks=RACKS, colors=COLOURS, dt=DT, replays=replays)
    template = Path(__file__).with_name("fleet.html").read_text(encoding="utf-8")
    return template.replace("/*CONFIG*/", json.dumps(config, allow_nan=False)).encode("utf-8")


def experiment(variants):
    """Pair each coordinated trial with the exact same uncoordinated world."""
    OUT.mkdir(exist_ok=True)
    pilot = steering.load()
    replays, rows = {}, []
    for case, jobs in CASES.items():
        replays[case] = {}
        for n in range(variants+1):
            seed, tasks, speed = None, jobs, .5
            if n:
                seed = 999+n
                rng = np.random.default_rng(seed)
                tasks = [(tuple(a+rng.uniform(-.08, .08, 2)), tuple(b+rng.uniform(-.08, .08, 2)))
                         for a, b in jobs]
                speed = rng.uniform(.38, .65)
            for mode in ("Independent", "Coordinated"):
                f = Fleet(case, pilot, mode == "Coordinated", jobs=tasks, shuttle_speed=speed)
                if not n:
                    frames = replays[case][mode] = [snapshot(f)]
                while f.result == "Running":
                    f.advance()
                    if not n:
                        frames.append(snapshot(f))
                rows.append(dict(case=case, mode=mode, seed=seed, robots=len(tasks),
                                 shuttle_mps=f.speed or None, result=f.result,
                                 elapsed_s=round(f.data.time, 3), min_center_m=round(f.minimum, 3),
                                 yield_robot_s=round(sum(j.wait_s for j in f.jobs), 1),
                                 reroutes=sum(j.reroutes for j in f.jobs)))
        print(case, "finished", flush=True)
    with (OUT/"fleet.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"traffic_replay.html").write_bytes(page(replays))
    for mode in ("Independent", "Coordinated"):
        trials = [r for r in rows if r["mode"] == mode]
        print(mode, {status: sum(r["result"] == status for r in trials)
                     for status in ("Complete", "Contact", "Timeout")})


def delivery_snapshot(view):
    """The browser receives the same rendered panel as the MP4."""
    buf = io.BytesIO()
    view.frame(live=True).save(buf, "JPEG", quality=90)
    f = view.f
    return dict(frame=base64.b64encode(buf.getvalue()).decode("ascii"),
                evaluation=f.evaluation() if f.result != "Running" else None,
                result=f.result, held=[j.held for j in f.jobs],
                pairs=[o.indices for o in f.orders], seed=f.seed)


class Handler(BaseHTTPRequestHandler):
    """One local operator. Simulation time advances only on a step request."""
    def respond(self, data, content="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            if self.server.traffic:
                self.respond(page(), "text/html")
            else:
                self.respond(Path(__file__).with_name("delivery.html").read_bytes(), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/simulation" or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                return self.send_error(400)
            msg = json.loads(self.rfile.read(length))
            fleet = self.server.fleet
            action = msg["action"]
            if action == "reset":
                coordinated = msg["mode"] == "Coordinated"
                if self.server.traffic:
                    case = msg["case"]
                    jobs = CASES[case]
                    if case == "Junction" and msg.get("count") == 3:
                        jobs = jobs[:3]
                    fleet = Fleet(case, self.server.pilot, coordinated, jobs=jobs)
                else:
                    count = msg["count"]
                    if count not in PRESETS:
                        raise ValueError("Choose 2–4 robots.")
                    fleet = Delivery(self.server.pilot, count, coordinated,
                                     seed=msg.get("seed"), pairs=msg.get("pairs"))
                    if self.server.view:
                        self.server.view.close()
                    self.server.view = delivery_video.DeliveryView(fleet)
                self.server.fleet = fleet
            elif fleet is None:
                raise ValueError("Initialize the simulation first.")
            elif action == "step":
                fleet.advance()
            elif action == "hold":
                job = fleet.jobs[msg["index"]]
                job.held = not job.held
                job.waiting = False
            elif action == "label" and not self.server.traffic:
                fleet.relabel(msg["index"], msg["indices"])
            elif action == "goal" and self.server.traffic:
                fleet.dispatch(msg["index"], (float(msg["x"]), float(msg["y"])))
            else:
                raise ValueError("Unknown action")
            state = snapshot(fleet) if self.server.traffic else delivery_snapshot(self.server.view)
            self.respond(json.dumps(state, allow_nan=False).encode())
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self.respond(json.dumps(dict(error=str(exc))).encode(), status=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--traffic", action="store_true", help="Use the schematic traffic tests without CNN")
    parser.add_argument("--export", action="store_true", help="Save results and replay instead of serving live")
    parser.add_argument("--variants", type=int, default=0, help="Extra randomized pairs per case with --export")
    args = parser.parse_args()
    if args.variants < 0 or (args.variants and not args.export):
        parser.error("Use --export with a nonnegative variant count")
    if args.export:
        if args.traffic or args.variants:
            experiment(args.variants)
        else:
            print(delivery_video.export())
        return
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.pilot = steering.load()
        server.traffic = args.traffic
        server.fleet = server.view = None
        print(f"Open http://127.0.0.1:{server.server_port}/ in one tab. Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if server.view:
                server.view.close()


if __name__ == "__main__":
    main()
