"""Training and benchmark entry points for the MiniInkling-2 text model."""

import argparse


def main(argv):
    parser = argparse.ArgumentParser(prog="minifrontier inkling2", description=__doc__)
    parser.add_argument("operation", choices=("prepare", "train", "evaluate"))
    operation = parser.parse_args(argv[:1]).operation
    if operation == "prepare":
        from minifrontier.data.miniinkling2 import main as run
    elif operation == "train":
        from minifrontier.training.miniinkling2 import main as run
    else:
        from minifrontier.evaluation.miniinkling2 import main as run

    run(argv[1:])
