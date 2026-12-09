"""Export a raw TorchNPU profile using a personal copy of CANN's profiler."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Raw directory ending in _ascend_pt")
    parser.add_argument("--tool-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.tool_root.resolve(strict=True)
    trace = args.trace.resolve(strict=True)
    required = (root / "bin/msprof",
                root / "tools/profiler/profiler_tool/analysis/msprof/msprof.py")
    for path in required:
        if not path.is_file() or path.stat().st_uid != os.getuid():
            parser.error(f"Need a user-owned profiler executable and analysis package: {path}")
    if not trace.is_dir() or not trace.name.endswith("_ascend_pt"):
        parser.error("Expected a raw TorchNPU _ascend_pt trace directory")

    # Initialise TorchNPU with the course runtime before redirecting offline export.
    import torch_npu

    os.environ["PATH"] = str(root / "bin") + os.pathsep + os.environ["PATH"]
    os.environ["ASCEND_HOME_PATH"] = str(root)
    os.environ["ASCEND_TOOLKIT_HOME"] = str(root)
    torch_npu.profiler.profiler.analyse(str(trace))
    csv = sorted({p.name for p in trace.rglob("*.csv")})
    if not {"kernel_details.csv", "step_trace_time.csv"}.issubset(csv):
        raise RuntimeError(f"Incomplete profile export: {csv}")
    print(json.dumps({"csv": csv, "trace": any(trace.rglob("trace_view.json"))}))


if __name__ == "__main__":
    main()
