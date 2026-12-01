"""Linux namespace checks for prediction-only execution (not a hostile-code sandbox)."""
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sudo_identity():
    try:
        uid, gid = int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Run via sudo from the ordinary experiment user") from exc
    if uid <= 0 or gid < 0:
        raise RuntimeError("OCR workers must not run as root")
    return {"user": uid, "group": gid, "extra_groups": []}


def namespace_check():
    result = {}
    for name in ("mnt", "net"):
        current = os.readlink(f"/proc/self/ns/{name}")
        host = os.readlink(f"/proc/1/ns/{name}")
        if current == host:
            raise RuntimeError(f"Missing private {name} namespace")
        result[name] = {"current": current, "host": host}
    devices = [line.split(":",1)[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]]
    if any(name != "lo" for name in devices):
        raise RuntimeError(f"Non-loopback network interfaces present: {devices}")
    result["network_interfaces"] = devices
    return result


def check_isolation(dataset):
    if Path(dataset).resolve() != ROOT / "datasets":
        raise RuntimeError("Formal Test requires the canonical repository dataset")
    result = namespace_check()
    path = ROOT / "datasets/labels.csv"
    info, null = path.stat(), Path("/dev/null").stat()
    if not stat.S_ISCHR(info.st_mode) or info.st_rdev != null.st_rdev or path.read_bytes() != b"":
        raise RuntimeError("Authoritative labels are not masked by /dev/null")
    return {**result, "labels_masked": True, "worker_uid": sudo_identity()["user"]}
