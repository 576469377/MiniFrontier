"""Training and benchmark entry points for the MiniInkling-2 text model."""

import argparse
import os

from minifrontier.storage import default_reserve_gib


def main(argv):
    parser = argparse.ArgumentParser(prog="minifrontier inkling2", description=__doc__)
    parser.add_argument("operation", choices=("prepare", "train", "evaluate"))
    operation = parser.parse_args(argv[:1]).operation
    if operation == "prepare":
        from minifrontier.data.miniinkling2 import main as run
    elif operation == "train":
        from minifrontier.training.miniinkling2 import main as run

        if int(os.environ.get("WORLD_SIZE", "1")) == 1:
            previous = default_reserve_gib.set(1)
            try:
                run(argv[1:])
            finally:
                default_reserve_gib.reset(previous)
            return
    else:
        from minifrontier.evaluation.miniinkling2 import main as run

    run(argv[1:])
