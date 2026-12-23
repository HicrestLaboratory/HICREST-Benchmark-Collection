#!/usr/bin/env python3

import argparse
import math


BYTES_PER_VERTEX = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the largest Graph500 scale within a memory budget."
    )
    parser.add_argument("--memory-gb", type=float, required=True)
    parser.add_argument("--fraction", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.memory_gb <= 0:
        raise SystemExit("--memory-gb must be positive")
    if not 0 < args.fraction <= 1:
        raise SystemExit("--fraction must be in the range (0, 1]")

    memory_bytes = args.memory_gb * (1024**3) * args.fraction
    scale = math.floor(math.log2(memory_bytes / BYTES_PER_VERTEX))
    print(scale)


if __name__ == "__main__":
    main()
