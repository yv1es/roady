import argparse
import shutil
from multiprocessing import Pool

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


def _demo_one(name):
    _, _, outcome = simulate(name)
    return summary(name, outcome)


def demo(args):
    names = args.scenarios or list(SCENARIOS)
    with Pool(len(names)) as pool:
        for line in pool.imap(_demo_one, names):
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(prog="roady")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="simulate every scenario and print outcomes")
    p.add_argument("scenarios", nargs="*", choices=[*SCENARIOS, []])
    p.set_defaults(func=demo)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
