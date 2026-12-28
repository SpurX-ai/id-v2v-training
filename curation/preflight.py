"""Non-destructive full-frame FFmpeg scan; scores are candidates, not labels."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("clips")
OUT = Path("annotations")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def inspect(path):
    rel = path.relative_to(ROOT)
    dest = OUT / "preflight" / rel.with_suffix(".json")
    stat = path.stat()
    if dest.exists():
        old = json.loads(dest.read_text())
        if (
            old.get("size") == stat.st_size
            and old.get("mtime_ns") == stat.st_mtime_ns
            and old.get("status") == "scanned"
        ):
            return old
    start = time.time()
    temp = OUT / "work" / (rel.parent.name + "-" + path.stem + ".metadata")
    temp.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema_version": 1,
        "path": str(rel),
        "source_id": rel.parent.name,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "review_status": "unreviewed",
        "method": "FFmpeg scdet proxy at width 256; not optical flow or semantic motion",
        "cut_threshold": 12.0,
        "status": "running",
    }
    try:
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_frames,duration:format=duration",
                    "-of",
                    "json",
                    str(path),
                ],
                timeout=30,
            )
        )
        rec["video"] = probe["streams"][0]
        rec["duration"] = float(
            rec["video"].get("duration") or probe["format"]["duration"]
        )
        vf = f"scale=256:-2,blackdetect=d=0.2:pix_th=0.0625:pic_th=0.995,scdet=t=12,metadata=mode=print:key=lavfi.scd.score:file={temp}"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            vf,
            "-filter_threads",
            "1",
            "-f",
            "null",
            "-",
        ]
        run = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=240,
        )
        if run.returncode:
            raise RuntimeError(run.stderr[-2000:])
        frames = []
        current = None
        for line in temp.read_text().splitlines():
            m = re.search(r"frame:(\d+)\s+pts:(-?\d+)\s+pts_time:([\d.eE+-]+)", line)
            if m:
                current = {
                    "frame_index": int(m[1]),
                    "pts": int(m[2]),
                    "time_seconds": float(m[3]),
                }
                frames.append(current)
            elif line.startswith("lavfi.scd.score=") and current is not None:
                current["change_score"] = float(line.split("=", 1)[1])
        if not frames:
            raise RuntimeError("No frame metadata produced")
        cuts = [f for f in frames if f.get("change_score", 0) >= 12]
        intervals = []
        for m in re.finditer(
            r"black_start:([\d.]+) black_end:([\d.]+) black_duration:([\d.]+)",
            run.stderr,
        ):
            intervals.append(
                {
                    "start": float(m[1]),
                    "end_last_frame": float(m[2]),
                    "reported_duration": float(m[3]),
                }
            )
        scores = sorted(
            f.get("change_score", 0)
            for f in frames[1:]
            if f.get("change_score", 0) < 12
        )
        percentile = lambda q: (
            scores[min(len(scores) - 1, int(q * (len(scores) - 1)))] if scores else 0
        )
        rec.update(
            status="scanned",
            decoded_frames=len(frames),
            frames=frames,
            cut_candidates=cuts,
            black_candidates=intervals,
            change_p50=percentile(0.5),
            change_p90=percentile(0.9),
            change_p99=percentile(0.99),
            dynamic_candidate=bool(cuts) or percentile(0.9) >= 1.0,
            candidate_reason="cuts_or_frame_change_proxy; requires object/event verification",
        )
        rec["mostly_black_candidate"] = (
            sum(x["reported_duration"] for x in intervals) >= rec["duration"] * 0.95
        )
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        rec["sha256"] = h.hexdigest()
    except Exception as e:
        rec.update(status="error", error=type(e).__name__ + ": " + str(e))
    rec.update(elapsed_seconds=round(time.time() - start, 3), finished_at=time.time())
    atomic(dest, rec)
    temp.unlink(missing_ok=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    videos = sorted(ROOT.rglob("*.mp4"))
    if args.limit:
        videos = videos[: args.limit]
    start = time.time()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(inspect, videos):
            rows.append({k: v for k, v in r.items() if k != "frames"})
            status = {
                "stage": "preflight",
                "status": "running",
                "done": len(rows),
                "total": len(videos),
                "errors": sum(x["status"] == "error" for x in rows),
                "elapsed_seconds": round(time.time() - start),
                "updated_at": time.time(),
            }
            atomic(OUT / "preflight-status.json", status)
            if len(rows) % 25 == 0:
                print(json.dumps(status), flush=True)
    status.update(status="completed", updated_at=time.time())
    atomic(OUT / "preflight-status.json", status)
    atomic(
        OUT / "preflight-index.json",
        {
            "records": rows,
            "status": status,
            "notice": "Candidates only. Originals were not modified; no final training acceptance yet.",
        },
    )
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
