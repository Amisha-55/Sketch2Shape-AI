import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from dotenv import load_dotenv

from .errors import Sketch2ShapeError
from .mesh_validation import validate_mesh_file
from .preprocessing import MAX_UPLOAD_BYTES, prepare_sketch


def main() -> int:
    parser = argparse.ArgumentParser(description="Local sketch preparation and mesh validation. No remote generation.")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("preprocess")
    prep.add_argument("image", type=Path)
    prep.add_argument("--output-dir", type=Path, required=True, help="New directory; existing directories are refused.")
    mesh = commands.add_parser("validate-mesh")
    mesh.add_argument("mesh", type=Path)
    mesh.add_argument("--require-texture", action="store_true")
    args = parser.parse_args()
    load_dotenv(override=False)
    try:
        if args.command == "validate-mesh":
            print(json.dumps(validate_mesh_file(args.mesh, args.require_texture).to_dict(), indent=2))
        else:
            if args.image.stat().st_size > MAX_UPLOAD_BYTES:
                raise Sketch2ShapeError("Input exceeds 10 MiB.")
            result = prepare_sketch(args.image.read_bytes())
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / "prepared.png").write_bytes(result.png)
            (args.output_dir / "edges.png").write_bytes(result.edges_png)
            metadata = asdict(result)
            metadata.pop("png")
            metadata.pop("edges_png")
            (args.output_dir / "preprocessing.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print(json.dumps(metadata, indent=2))
    except (Sketch2ShapeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
