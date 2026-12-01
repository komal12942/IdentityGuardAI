"""Build and freeze the Track 1 identity-grouped split.

Usage (from the repository root):

    .\\ml_env\\Scripts\\python.exe ml\\scripts\\freeze_split.py --seed 0

The split is frozen once. Re-running with an identical result is a no-op;
producing a different assignment requires ``--force`` and should be treated as
a new protocol version.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityguard_ml import config  # noqa: E402
from identityguard_ml.config import rel_to_repo  # noqa: E402
from identityguard_ml.manifest import load_manifest_csv  # noqa: E402
from identityguard_ml.split import build_split_document  # noqa: E402
from identityguard_ml.utils import (  # noqa: E402
    read_json,
    sha256_file,
    write_json_atomic,
    write_text_atomic,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(config.TRAIN_MANIFEST_CSV))
    parser.add_argument("--output", default=str(config.SPLIT_JSON))
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing split with a different hash.",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Training manifest not found: {manifest_path}. Run build_manifest.py first."
        )

    rows = load_manifest_csv(manifest_path)
    manifest_sha = sha256_file(manifest_path)

    meta_path = manifest_path.with_suffix(".meta.json")
    if meta_path.is_file():
        recorded_sha = read_json(meta_path).get("manifest_sha256")
        if recorded_sha and recorded_sha != manifest_sha:
            raise RuntimeError(
                "Manifest hash does not match its metadata; rebuild the manifest "
                "instead of freezing a modified file."
            )

    document = build_split_document(rows, seed=args.seed, manifest_sha256=manifest_sha)
    digest = document["split_sha256"]

    if output_path.is_file() and not args.force:
        existing = read_json(output_path)
        if existing.get("split_sha256") != digest:
            raise RuntimeError(
                "A different frozen split already exists at "
                f"{rel_to_repo(output_path)}. Refusing to overwrite without --force."
            )
        print(f"Split already frozen with identical hash: {digest}")

    write_json_atomic(output_path, document)
    sha_path = output_path.with_suffix(".sha256")
    write_text_atomic(sha_path, f"{digest}  {output_path.name}\n")

    summary = {
        "split": rel_to_repo(output_path),
        "split_sha256": digest,
        "manifest_sha256": manifest_sha,
        "seed": args.seed,
        "group_counts": {
            label: document["stats"][label]["group_count"]
            for label in config.SPLIT_LABELS
        },
        "image_counts": {
            label: document["stats"][label]["images"] for label in config.SPLIT_LABELS
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
