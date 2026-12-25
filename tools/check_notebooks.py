"""Run every notebook in a fresh Python process with a local IPython kernel."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def execute(path: Path, write: bool):
    """Capture text and inline plots, the two output formats used in the lab."""
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
    from ipykernel.inprocess.manager import InProcessKernelManager
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support

    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    code = [cell for cell in book.cells if cell.cell_type == "code"]
    if not code:
        raise ValueError(f"No code in {path}")
    print(f"Executing {path.name} ({len(code)} code cells)", flush=True)
    manager = InProcessKernelManager()
    manager.start_kernel()
    shell = manager.kernel.shell
    configure_inline_support(shell, os.environ["MPLBACKEND"])
    try:
        for index, cell in enumerate(code, 1):
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=True)
            if not result.success:
                print(f"Failed in code cell {index}\n{cell.source}", file=sys.stderr)
                result.raise_error()
            cell.execution_count = index
            cell.outputs = []
            for channel in ("stdout", "stderr"):
                text = getattr(captured, channel)
                if text:
                    if channel == "stderr":
                        print(text, file=sys.stderr)
                    cell.outputs.append(
                        nbformat.v4.new_output("stream", name=channel, text=text)
                    )
            for rich in captured.outputs:
                cell.outputs.append(
                    nbformat.v4.new_output(
                        "display_data", data=rich.data, metadata=rich.metadata or {}
                    )
                )
        nbformat.validate(book)
        if write:
            nbformat.write(book, path)
    finally:
        manager.shutdown_kernel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh outputs in place")
    parser.add_argument("--match", default="*.ipynb", help="Filename glob inside notebooks/")
    parser.add_argument("--single", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.single:
        execute(args.single, args.write)
        return
    paths = sorted((ROOT / "notebooks").glob(args.match))
    if not paths:
        parser.error("No notebooks matched")
    for path in paths:
        run = [sys.executable, str(Path(__file__).resolve()), "--single", str(path)]
        if args.write:
            run.append("--write")
        subprocess.run(run, check=True, cwd=path.parent)
    print(f"Passed {len(paths)} notebooks.")


if __name__ == "__main__":
    main()
