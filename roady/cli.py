import argparse
from multiprocessing import Pool
from pathlib import Path

from roady.render import View, make_gif, render_video, save_still
from roady.scenarios import SCENARIOS
from roady.sim import Simulation


def simulate(name: str):
    scenario = SCENARIOS[name]()
    frames, outcome = Simulation(scenario).run()
    return scenario, frames, outcome


def summary(name, outcome) -> str:
    return (
        f"{name:16s} {outcome.status:10s} t={outcome.time:5.1f}s  lane changes={outcome.lane_changes:2d}  "
        f"mean speed={outcome.mean_speed * 3.6:5.1f} km/h  closest approach={outcome.min_gap:4.2f} m"
    )


def _demo_one(job):
    name, out = job
    scenario, frames, outcome = simulate(name)
    save_still(scenario, frames, outcome, int(len(frames) * 0.45), out / f"{name}.png")
    return summary(name, outcome)


def demo(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = args.scenarios or list(SCENARIOS)
    with Pool(len(names)) as pool:
        for line in pool.imap(_demo_one, [(name, out) for name in names]):
            print(line, flush=True)
    print(f"stills written to {out}/")


def render(args):
    out, media = Path(args.out), Path(args.media)
    out.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    for name in args.scenarios or SCENARIOS:
        scenario, frames, outcome = simulate(name)
        print(summary(name, outcome), flush=True)
        tag = name if args.overlays == "full" else f"{name}_{args.overlays}"
        view = View(width_m=scenario.view_width, overlays=args.overlays, headline=args.headline)
        fps = 30
        start, duration = (0.0, scenario.duration) if args.full else scenario.highlight
        span = (int(start * fps), int((start + duration) * fps))
        playback = None if args.full else scenario.playback
        mp4 = render_video(
            scenario, frames, outcome, out / f"{tag}.mp4", view, workers=args.workers, span=span, playback=playback
        )
        gif_fps = args.gif_fps if duration <= 20.0 else min(args.gif_fps, 10)
        make_gif(mp4, media / f"{tag}.gif", width=args.gif_width, fps=gif_fps)
        if tag == args.hero:
            make_gif(mp4, media / "hero.gif", width=800, fps=args.gif_fps, start=1.0, duration=12.0)
        middle = min((span[0] + span[1]) // 2, len(frames) - 1)
        save_still(scenario, frames, outcome, middle, media / f"{tag}.png", view)
        print(f"  -> {mp4}, {media / f'{tag}.gif'}", flush=True)


def main():
    parser = argparse.ArgumentParser(prog="roady")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="simulate every scenario, print outcomes and save stills")
    p.add_argument("scenarios", nargs="*", choices=[*SCENARIOS, []])
    p.add_argument("--out", default="out")
    p.set_defaults(func=demo)
    p = sub.add_parser("render", help="render a 1080p highlight clip (mp4 + gif) per scenario")
    p.add_argument("scenarios", nargs="*", choices=[*SCENARIOS, []])
    p.add_argument("--out", default="out")
    p.add_argument("--media", default="media")
    p.add_argument("--overlays", default="full", choices=["full", "clean"])
    p.add_argument("--headline", action="store_true", help="draw the scenario title and subtitle")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gif-width", type=int, default=900)
    p.add_argument("--gif-fps", type=int, default=12)
    p.add_argument("--hero", default="overtake_exit")
    p.add_argument("--full", action="store_true", help="render whole runs instead of highlight clips")
    p.set_defaults(func=render)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
