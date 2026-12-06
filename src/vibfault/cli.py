from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import data, experiment, report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="vibfault")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="download the 40 CWRU recordings")
    d.add_argument("--dest", type=Path, default=Path("data/cwru"))
    d.add_argument("--base-url", default=data.OFFICIAL_URL, help="URL template with {id}")
    r = sub.add_parser("run", help="train, evaluate, quantise and export the C model")
    r.add_argument("--data", type=Path, default=Path("data/cwru"))
    r.add_argument("--out", type=Path, default=Path("results"))
    r.add_argument("--c-dir", type=Path, default=Path("c"))
    rp = sub.add_parser("report", help="write results/README block and plots")
    rp.add_argument("--out", type=Path, default=Path("results"))
    rp.add_argument("--readme", type=Path, default=Path("README.md"))
    a = p.parse_args(argv)
    if a.cmd == "data":
        data.download(a.dest, a.base_url)
    elif a.cmd == "run":
        experiment.run(a.data, a.out, a.c_dir)
    elif a.cmd == "report":
        res = json.loads((a.out / "results.json").read_text())
        report.write(res, a.out, a.readme)


if __name__ == "__main__":
    main()
