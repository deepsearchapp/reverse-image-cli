"""Command line and versioned result format."""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError

from . import commons, demo
from .match import Photo, compare, evidence, read_file

RANK = {"identical_bytes": 2, "visual_overlap": 1, "inconclusive": 0}


def rank(row):
    return RANK[row["verdict"]], row["inliers"]


def reason(exc):
    # Our own errors are written to be read. Others could repeat a local path.
    return str(exc) if isinstance(exc, ValueError) else type(exc).__name__


def inspect(data, candidates, load, proof):
    query = Photo(data)
    rows, failures = [], []
    best = None
    for item in candidates:
        try:
            photo = Photo(load(item))
            row = dict(item, **photo.info(), **compare(query, photo))
        except HTTPError as exc:
            if exc.code in (403, 429, 503):
                raise ValueError(f"Wikimedia returned HTTP {exc.code}. Stop and retry later") from exc
            failures.append(dict(label=item["label"], error=f"HTTP {exc.code}"))
            continue
        except Exception as exc:
            failures.append(dict(label=item["label"], error=reason(exc)))
            continue
        rows.append(row)
        if best is None or rank(row) > rank(best[0]):
            best = row, photo
    rows.sort(key=rank, reverse=True)
    report = dict(query=query.info(), results=rows, failures=failures, proofWritten=False,
                  status="partial" if failures else "complete")
    if best is None:
        report.update(status="error", error="No reference could be checked")
    elif proof and RANK[best[0]["verdict"]]:
        try:
            evidence(query, best[1], best[0], proof)
            report["proofWritten"] = True
        except OSError as exc:
            report.update(status="error", error=f"Could not write the comparison PNG: {exc.strerror}")
    return report


def run(args):
    if args.command == "demo":
        data, files = demo.samples()
        return inspect(data, [dict(label=k) for k in files], lambda r: files[r["label"]], args.proof)
    if args.command == "compare":
        if len(args.references) > 50:
            raise ValueError("Supply up to 50 references")
        refs = [dict(label=Path(p).name, index=i) for i, p in enumerate(args.references)]
        return inspect(read_file(args.query), refs,
                       lambda r: read_file(args.references[r["index"]]), args.proof)
    if args.proof and not args.query:
        raise ValueError("--proof requires --query")
    data = read_file(args.query) if args.query else None
    catalog = commons.catalog(args.title, args.limit)
    if data is None:
        return dict(catalog, status="complete")
    refs = catalog.pop("references")
    return dict(catalog, **inspect(data, refs, lambda r: commons.thumbnail(r["thumbnail"]), args.proof))


def human(report):
    if "article" in report:
        print(report["article"])
    for row in report.get("references", report.get("results", [])):
        print(ascii(row["label"]), row.get("verdict", "reference"))
        if "pairs" in row:
            print(f"  {row['inliers']}/{row['pairs']} aligned points | correlation {row['correlation']}"
                  f" | detail {row['detail']}" + (" | mirrored" if row["mirrored"] else ""))
            share = row["referenceShare"]
            if share is not None:
                print("  The query shows", f"{share:.0%}" if share >= 0.01 else "less than 1%", "of this picture")
        if "source" in row:
            print(" ", row["source"], "| file version", ascii(row["fileVersionAt"]))
            print("  author", ascii(row["authorHint"]), "| license", ascii(row["licenseHint"]))
    for error in report.get("failures", []):
        print(f"Skipped {ascii(error['label'])}: {error['error']}", file=sys.stderr)
    if "error" in report:
        print(ascii(report["error"])[1:-1], file=sys.stderr)
    if report.get("moreAvailable"):
        print("Limited sample. More images may be available.")
    if report.get("proofWritten"):
        print("Wrote PNG for the top result.")
    if report.get("results"):
        print("Check the source manually. Overlap alone cannot establish origin or location.")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(argv):
    parser = Parser(prog="reverse-image", description="Compare an image with candidate sources.")
    parser.add_argument("--version", action="version", version=version("reverse-image-cli"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in [("demo", "Compare a fictional cropped travel print offline"),
                              ("compare", "Compare local files offline"),
                              ("landmark", "Look up Commons references via English Wikipedia")]:
        command = sub.add_parser(name, help=description)
        command.add_argument("--json", action="store_true", help="Emit a single JSON report")
        command.add_argument("--proof", metavar="NEW.png", help="Write a local comparison PNG on a match")
        if name == "compare":
            command.add_argument("query")
            command.add_argument("references", nargs="+")
        if name == "landmark":
            command.add_argument("title", help="English Wikipedia article title (sent online)")
            command.add_argument("--query", help="Local image to compare with public thumbnails")
            command.add_argument("--limit", type=int, choices=range(1, 11), default=5)
    return parser.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        report = run(parse(argv))
    except Exception as exc:
        report = dict(status="error", error=f"HTTP {exc.code}" if isinstance(exc, HTTPError) else reason(exc))
    report["schemaVersion"] = 1
    if "--json" in argv:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        human(report)
    return {"complete": 0, "partial": 1, "error": 2}[report["status"]]
