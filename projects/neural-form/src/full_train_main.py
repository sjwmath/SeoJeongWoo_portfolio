from __future__ import annotations

import argparse
import json

from src.full_training import N_PROJECTION, run_full_training


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train FlyVis-to-EEG models on every official THINGS-EEG2 training image and participant."
    )
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--projection-dims", type=int, default=N_PROJECTION)
    parser.add_argument("--redownload", action="store_true", help="Redownload stimulus metadata and archive.")
    args = parser.parse_args()
    if args.frames < 2 or args.dt <= 0 or args.projection_dims < 1:
        parser.error("--frames must be >=2, --dt and --projection-dims must be positive")
    report = run_full_training(args.frames, args.dt, args.projection_dims, args.redownload)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
