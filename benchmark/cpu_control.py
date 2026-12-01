"""Temporary Intel CPU settings for the approved physical host."""
from pathlib import Path


def read_setting(path):
    return Path(path).read_text().strip()


def write_setting(path, value):
    Path(path).write_text(str(value))
    if read_setting(path) != str(value):
        raise RuntimeError(f"CPU setting readback mismatch: {path}, expected {value}")


def snapshot_cpu(root=Path("/sys/devices/system/cpu")):
    root = Path(root)
    turbo = root / "intel_pstate/no_turbo"
    value = read_setting(turbo)
    if value not in ("0", "1"):
        raise RuntimeError(f"Invalid no_turbo value: {value}")
    policies = {}
    for policy in sorted((root / "cpufreq").glob("policy*")):
        if "performance" not in read_setting(policy / "scaling_available_governors").split():
            raise RuntimeError(f"performance unavailable: {policy}")
        policies[str(policy)] = {name: read_setting(policy / name) for name in
                                 ("scaling_governor", "scaling_min_freq", "scaling_max_freq")}
    if not policies:
        raise RuntimeError("No CPU frequency policies found")
    return {"no_turbo_path": str(turbo), "no_turbo": value, "policies": policies}


def apply_cpu(original):
    # The kernel clamps min/max to the non-turbo range. Do not write limits
    # unnecessarily: intel_pstate normally restores them when Turbo returns.
    write_setting(original["no_turbo_path"], "1")
    for policy in original["policies"]:
        write_setting(Path(policy) / "scaling_governor", "performance")
    active = snapshot_cpu(Path(original["no_turbo_path"]).parent.parent)
    if active["no_turbo"] != "1" or set(active["policies"]) != set(original["policies"]):
        raise RuntimeError("CPU configuration not applied")
    for policy, settings in active["policies"].items():
        if settings["scaling_governor"] != "performance":
            raise RuntimeError(f"Governor not performance: {policy}")
        if int(settings["scaling_max_freq"]) > 2500000:
            raise RuntimeError(f"Non-turbo maximum exceeds approved CPU base frequency: {policy}: {settings}")
    return active


def check_cpu(active):
    if read_setting(active["no_turbo_path"]) != "1":
        raise RuntimeError("Turbo unexpectedly enabled during benchmark")
    for policy, settings in active["policies"].items():
        for name, value in settings.items():
            if read_setting(Path(policy) / name) != value:
                raise RuntimeError(f"CPU setting changed during benchmark: {policy}/{name}")


def restore_cpu(original):
    errors = []
    def restore(path, value):
        try:
            if read_setting(path) != value:
                write_setting(path, value)
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    # Stop requesting maximum performance before re-enabling Turbo.
    for policy, settings in original["policies"].items():
        restore(Path(policy) / "scaling_governor", settings["scaling_governor"])
    restore(original["no_turbo_path"], original["no_turbo"])
    for policy, settings in original["policies"].items():
        base = Path(policy)
        # Normally the kernel restores limits automatically. Only repair
        # mismatches, keeping min <= max during each write.
        try:
            if int(read_setting(base / "scaling_min_freq")) > int(settings["scaling_max_freq"]):
                restore(base / "scaling_min_freq", settings["scaling_min_freq"])
            restore(base / "scaling_max_freq", settings["scaling_max_freq"])
            restore(base / "scaling_min_freq", settings["scaling_min_freq"])
        except Exception as exc:
            errors.append(f"{policy}: {exc}")
    try:
        actual = snapshot_cpu(Path(original["no_turbo_path"]).parent.parent)
        if actual != original:
            errors.append(f"CPU restoration readback mismatch: expected {original}, got {actual}")
    except Exception as exc:
        errors.append(f"CPU restoration verification failed: {exc}")
    return errors
