"""Fetch a named member of the public DesignSafe Post-EQ10 catalogue."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import requests


HERE = Path(__file__).resolve().parent
API = "https://www.designsafe-ci.org/api/datafiles/tapis/public/preview/nees.public/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="Exact names from the original catalogue, for example IMG_3329.jpg")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalogue = json.loads((HERE/"DesignSafe_EQ10原目录.json").read_text())["listing"]
    files = {entry["name"]: entry for entry in catalogue if entry["name"].lower().endswith(".jpg")}
    hashes = {}
    receipt = HERE/"EQ10预览与原片_元数据及校验.csv"
    if receipt.is_file():
        with receipt.open(encoding="utf-8-sig") as handle:
            hashes = {row["name"]: row.get("original_sha256","") for row in csv.DictReader(handle)}
    args.output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for name in args.names:
            entry = files[name]
            request = session.get(API+quote(entry["path"].strip("/"),safe="/")+"/", timeout=30)
            request.raise_for_status()
            image = session.get(request.json()["href"],timeout=90)
            image.raise_for_status()
            raw = image.content
            digest = hashlib.sha256(raw).hexdigest()
            if len(raw)!=entry["length"] or not raw.startswith(b"\xff\xd8\xff"):
                raise ValueError(f"Expected archived JPEG and catalogue byte length for {name}")
            if hashes.get(name) and hashes[name]!=digest:
                raise ValueError(f"Archived content differs from saved hash for {name}")
            output = args.output/name
            if output.exists():
                if hashlib.sha256(output.read_bytes()).hexdigest()!=digest:
                    raise FileExistsError(f"Existing different file: {output}")
            else:
                temp = output.with_suffix(output.suffix+".part")
                temp.write_bytes(raw)
                temp.replace(output)
            print(name, len(raw), digest)


if __name__=="__main__":
    main()
