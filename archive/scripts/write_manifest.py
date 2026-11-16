"""Hash the transfer bundle, then verify with --verify after uploading it."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/"audit"/"transfer_manifest.json"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        records=json.loads(MANIFEST.read_text(encoding="utf-8"))
        for row in records:
            path=ROOT/row["path"]
            if not path.is_file() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise SystemExit(f"Integrity mismatch: {row['path']}")
        print(f"Verified {len(records)} files")
    else:
        records=[]
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file() or path==MANIFEST or "__pycache__" in path.parts or path.is_relative_to(ROOT/"results"):
                continue
            records.append({"path":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size,"sha256":digest(path)})
        MANIFEST.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"Manifest: {len(records)} files, {sum(r['bytes'] for r in records)/1e9:.3f} GB")


if __name__=="__main__":
    main()
