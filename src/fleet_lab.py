"""Local fleet controls and offline experiments. Run python -m src.fleet_lab --help."""
import argparse
import csv
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from . import steering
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
    (OUT/"fleet_replay.html").write_bytes(page(replays))
    for mode in ("Independent", "Coordinated"):
        trials = [r for r in rows if r["mode"] == mode]
        print(mode, {status: sum(r["result"] == status for r in trials)
                     for status in ("Complete", "Contact", "Timeout")})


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
            self.respond(page(), "text/html")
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
                case = msg["case"]
                jobs = CASES[case]
                if case == "Junction" and msg.get("count") == 3:
                    jobs = jobs[:3]
                fleet = Fleet(case, self.server.pilot, msg["mode"] == "Coordinated", jobs=jobs)
                self.server.fleet = fleet
            elif action == "step":
                fleet.advance()
            elif action == "hold":
                job = fleet.jobs[msg["index"]]
                job.held = not job.held
                job.waiting = False
            elif action == "goal":
                fleet.dispatch(msg["index"], (float(msg["x"]), float(msg["y"])))
            else:
                raise ValueError("Unknown action")
            self.respond(json.dumps(snapshot(fleet), allow_nan=False).encode())
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self.respond(json.dumps(dict(error=str(exc))).encode(), status=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", action="store_true", help="Save paired CSV and standalone HTML replay")
    parser.add_argument("--variants", type=int, default=0, help="Extra randomized pairs per case with --export")
    args = parser.parse_args()
    if args.variants < 0 or (args.variants and not args.export):
        parser.error("Use --export with a nonnegative variant count")
    if args.export:
        experiment(args.variants)
        return
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.pilot = steering.load()
        server.fleet = Fleet("Crossing", server.pilot)
        print(f"Open http://127.0.0.1:{server.server_port}/ in one tab. Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
