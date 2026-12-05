"""Verify one completed Stage 0.2 case against on-disk compilation evidence."""
import hashlib
import json
import re
import sys
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(work, supervisor, count):
    case = f"C{count}"
    compute_path = supervisor / f"{case}_COMPUTE.json"
    stderr_path = supervisor / f"{case}_COMPILER.log"
    audit_path = work / "evidence" / "python_fs_audit.jsonl"
    roots = work / "runtime"
    inductor = roots / "inductor"
    triton = roots / "triton"

    compute = json.loads(compute_path.read_text())
    stderr = stderr_path.read_text(errors="replace")
    audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
    removals = {Path(e["args"][0]) for e in audit
                if e["event"] == "os.rmdir" and e["decision"] == "allow_attempt"}
    activations = sorted({e["pid"] for e in audit if e["event"] == "guard.activate"})
    outside_denials = []
    for event in audit:
        if event["decision"] == "deny":
            target = Path(event["args"][0]) if event["args"] else None
            expected_root_boundary = event["event"] == "os.rmdir" and target in {
                roots / "triton", roots / "inductor", roots / "tmp", roots / "cuda",
            }
            if not expected_root_boundary:
                outside_denials.append(event)

    publishes = []
    for event in audit:
        if event["event"] != "os.rename" or event["decision"] != "allow_attempt":
            continue
        source, destination = map(Path, event["args"][:2])
        temp = source.parent
        if not temp.is_relative_to(triton) or not temp.name.startswith("tmp.pid_"):
            continue
        if destination.parent == temp.parent and destination.is_file() and temp in removals and not temp.exists():
            publishes.append({
                "temporary_directory": str(temp.relative_to(work)),
                "published": str(destination.relative_to(work)),
                "published_size": destination.stat().st_size,
                "published_sha256": sha256(destination),
                "pid": event["pid"],
            })

    reported_paths = set(re.findall(r"Output code written to:\s+(\S+\.py)", stderr))
    wrappers = []
    for file in sorted(inductor.rglob("*.py")):
        source = file.read_text(errors="replace")
        header = re.search(r"^# AOT ID:.*_(forward|backward)\b", source, re.MULTILINE)
        if header and "async_compile.triton(" in source:
            wrappers.append({
                "phase": header[1], "path": str(file.relative_to(work)),
                "bytes": file.stat().st_size, "sha256": sha256(file),
                "logged_output_path": str(file) in reported_paths,
            })
    phases = {item["phase"] for item in wrappers if item["logged_output_path"]}
    cubins = list(triton.rglob("*.cubin")) + list(inductor.rglob("*.cubin"))
    temporary_triton = [str(p.relative_to(work)) for p in triton.rglob("tmp.pid_*")]
    temporary_general = sorted(p.name for p in (roots / "tmp").iterdir() if p.name != ".cache_root_keep")
    sentinels = sorted(str(p.relative_to(work)) for p in roots.glob("*/.cache_root_keep"))
    markers = {
        "forward_graph": "Forward graph" in stderr,
        "backward_graph": "Backward graph" in stderr,
    }
    checks = {
        "synthetic_compute_pass": compute["status"] == "PASS_SYNTHETIC_COMPUTATION",
        "compiler_python_activated": len(activations) >= 2,
        "no_unexpected_python_guard_denial": not outside_denials,
        "triton_publish_and_leaf_cleanup": bool(publishes) and not temporary_triton,
        "triton_forward_backward_wrappers": phases == {"forward", "backward"},
        "aot_forward_backward_graphs": all(markers.values()),
        "cuda_kernel_cubins": bool(cubins),
        "sentinels_present": len(sentinels) == 9,
    }
    return {
        "status": "PASS_COLD_CUDA_CASE" if all(checks.values()) else "HOLD_EVIDENCE",
        "count": count, "checks": checks, "wrapper_evidence": wrappers,
        "python_guard_pids": activations, "triton_publishes": publishes,
        "cuda_kernel_cubin_count": len(cubins), "guard_denials_unexpected": outside_denials,
        "remaining_triton_tmp_pid_dirs": temporary_triton,
        "remaining_general_tmp_entries": temporary_general,
        "sentinels": sentinels, "graph_markers": markers,
        "compiler_log_sha256": sha256(stderr_path), "python_fs_audit_sha256": sha256(audit_path),
    }


if __name__ == "__main__":
    result = inspect(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["status"] == "PASS_COLD_CUDA_CASE" else 1)

