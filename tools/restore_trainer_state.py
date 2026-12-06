"""Reassemble the optimizer state from a LearnTransformer checkpoint release."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def restore(directory):
    manifest = json.loads((directory / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    state = manifest["trainer_state"]
    destination = directory / state["filename"]
    if destination.exists():
        with destination.open("rb") as current:
            if destination.stat().st_size == state["bytes"] and hashlib.file_digest(current, "sha256").hexdigest() == state["sha256"]:
                return destination
        raise FileExistsError(destination)
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".trainer-state-", delete=False) as assembled:
        temporary = Path(assembled.name)
        try:
            for name in state["parts"]:
                spec = manifest["files"][name]
                part = directory / name
                if part.stat().st_size != spec["bytes"]:
                    raise ValueError(f"Wrong size: {name}")
                part_digest = hashlib.sha256()
                with part.open("rb") as stream:
                    while block := stream.read(8 * 1024**2):
                        digest.update(block)
                        part_digest.update(block)
                        size += len(block)
                        assembled.write(block)
                if part_digest.hexdigest() != spec["sha256"]:
                    raise ValueError(f"Checksum mismatch: {name}")
            if size != state["bytes"] or digest.hexdigest() != state["sha256"]:
                raise ValueError("Combined trainer state does not match the checkpoint manifest")
            assembled.close()
            temporary.rename(destination)
        except Exception:
            assembled.close()
            temporary.unlink(missing_ok=True)
            raise
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the release manifest and optimizer parts")
    print(restore(parser.parse_args().directory))
