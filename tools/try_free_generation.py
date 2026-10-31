"""Run one authorized anonymous free attempt; never silently switch providers."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

# Support python tools/try_free_generation.py from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch2shape.free_run import generate_free

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["trellis2", "hunyuan2"], default="trellis2")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = asyncio.run(generate_free(args.image, args.output_dir, backend=args.backend, timeout=args.timeout, seed=args.seed))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "validated" else 1)
