"""Run DriveRender on prepared RealityView scene directories."""

import argparse

from driverender.cli import add_prepared_options, parse_generation_args, run_cases

from . import CASE_TYPES, add_options, configuration, frame_count, input_root


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m realityview.inference", description=__doc__, allow_abbrev=False
    )
    add_options(parser, allow_input_dir=True)
    add_prepared_options(parser)
    args = parse_generation_args(parser, argv)
    cfg = configuration(parser, args)
    if "prepared_inputs" in cfg:
        cases = [
            dict(
                id=f"{folder.parent.name}_{folder.name}",
                input_dir=folder.resolve(),
                scene=folder.name,
                type="realityview",
            )
            for folder in cfg["prepared_inputs"]
        ]
    else:
        root = input_root(cfg)
        prefix = {
            "argoverse2": "argoverse2_",
            "nuscenes": "nuscenes_test_",
            "pandaset": "",
        }[cfg["dataset"]]
        path = cfg["trajectory"]
        cases = [
            dict(
                id=f"{path}_{prefix}{scene}_{root.name}",
                input_dir=(root / scene).resolve(),
                scene=scene,
                type=CASE_TYPES[path],
                num_frames=frame_count(cfg),
            )
            for scene in args.scene
        ]
    run_cases(parser, args, cases)


if __name__ == "__main__":
    main()
