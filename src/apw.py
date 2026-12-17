"""
apw.py - Command-line steps of the APW comparison (COLMAP + 3DGS against robot poses + 3DGS).

    python -m src.apw reference  --scan <scan_dir> --out <scene>/reference.txt
    python -m src.apw prepare-go --scan <scan_dir> --out <scene>
    python -m src.apw compare    --splat <run>/step_030000/splat.ply --out <run>/plant_gaussians.ply \\
                                 --mvs <scan_dir>/reconstruction/cloud.ply

The Makefile target `make apw SCAN=<scan>` runs them in order (see README).

  reference   camera centres of the robot poses, for aligning a COLMAP scene to the robot frame
  prepare-go  training scene with the robot poses and the Go MVS cloud, no COLMAP run
  compare     opaque Gaussians inside the plant box as a point cloud, compared with the Go MVS cloud
"""

from __future__ import annotations

import argparse
import os

from src.cloud_compare import PLANT_BOX, compare, plant_cloud
from src.ply import read_points, write_points
from src.robot_scan import load_frames, write_alignment_reference, write_known_pose_scene


def parse_box(text: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 6:
        raise argparse.ArgumentTypeError("expected xmin,ymin,zmin,xmax,ymax,zmax")
    return values


def cmd_reference(args) -> None:
    frames = load_frames(os.path.join(args.scan, args.poses))
    write_alignment_reference(frames, args.out)
    print(f"{len(frames)} camera centres -> {args.out}")


def cmd_prepare_go(args) -> None:
    summary = write_known_pose_scene(args.scan, args.out, args.poses, args.intrinsics, args.cloud, args.random_points)
    print(f"{os.path.basename(os.path.normpath(args.scan))}: {summary}")


def cmd_compare(args) -> None:
    plant = plant_cloud(args.splat, args.box, args.min_opacity)
    print(f"{plant.total} Gaussians, {plant.inside} inside the plant box, "
          f"{len(plant.xyz)} of those with opacity >= {args.min_opacity}")
    write_points(args.out, plant.xyz, plant.rgb)
    if args.mvs:
        mvs_xyz, _ = read_points(args.mvs)
        to_mvs, from_mvs = compare(plant.xyz, mvs_xyz)
        print(f"compared with {args.mvs} ({len(mvs_xyz)} points):")
        print(f"  3DGS -> MVS (how close the Gaussians are to the MVS surface): {to_mvs}")
        print(f"  MVS -> 3DGS (how much of the MVS surface the Gaussians cover): {from_mvs}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("reference", help="camera centres for COLMAP's model_aligner")
    p.add_argument("--scan", required=True, help="scan folder")
    p.add_argument("--out", required=True, help="reference.txt to write")
    p.add_argument("--poses", default="poses_refined.json", help="poses file in the scan folder")
    p.set_defaults(run=cmd_reference)

    p = sub.add_parser("prepare-go", help="training scene from the robot poses and the Go MVS cloud")
    p.add_argument("--scan", required=True, help="scan folder")
    p.add_argument("--out", required=True, help="scene folder to write (images/, sparse/0/)")
    p.add_argument("--poses", default="poses_refined.json", help="poses file in the scan folder")
    p.add_argument("--intrinsics", default="intrinsics_calibrated.json", help="intrinsics file in the scan folder")
    p.add_argument("--cloud", default=None, help="starting points (default: <scan>/reconstruction/cloud.ply)")
    p.add_argument("--random-points", type=int, default=20_000, help="random background points")
    p.set_defaults(run=cmd_prepare_go)

    p = sub.add_parser("compare", help="plant Gaussians as a point cloud, compared with the Go MVS cloud")
    p.add_argument("--splat", required=True, help="trained splat.ply")
    p.add_argument("--out", required=True, help="plant point cloud to write (.ply)")
    p.add_argument("--mvs", default=None, help="MVS cloud (.ply) to compare with")
    p.add_argument("--box", type=parse_box, default=PLANT_BOX, help="plant box, xmin,ymin,zmin,xmax,ymax,zmax [m]")
    p.add_argument("--min-opacity", type=float, default=0.5)
    p.set_defaults(run=cmd_compare)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
