"""Headless multi-account pipeline. Configuration may come entirely from Compose."""
from __future__ import annotations

from itertools import product
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from . import routing

LOG = logging.getLogger("spbf.headless")
VALID_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
VALID_ENV = re.compile(r"^[A-Z][A-Z0-9_]*$")
VALID_SPACES = frozenset({"personal", "shared"})
# Only expose commands that neither write to the NAS nor enqueue proposals.
EXEC_COMMANDS = ("check", "eval", "report")


def _positive_int(name: str, default: int, *, minimum: int = 1) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def load_accounts(path: Path | None = None) -> list[dict[str, Any]]:
    """Read a Compose JSON environment variable, with legacy file fallback."""
    raw = os.environ.get("SPBF_ACCOUNTS_JSON") if path is None else None
    if raw is not None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("SPBF_ACCOUNTS_JSON is not valid JSON") from exc
    else:
        path = path or Path(os.environ.get("SPBF_ACCOUNTS_FILE", "/etc/spbf/accounts.json"))
        if not path.is_file():
            raise ValueError("Set SPBF_ACCOUNTS_JSON in the Compose environment")
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Account configuration must be a JSON object")
    entries = data.get("accounts")
    if not isinstance(entries, list) or not entries:
        raise ValueError("accounts.json requires a nonempty 'accounts' array")
    result = []
    used = set()
    shared_count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each account must be an object")
        account_id = entry.get("id")
        username = entry.get("username")
        secret_env = entry.get("password_env")
        spaces = entry.get("spaces")
        if not isinstance(account_id, str) or not VALID_ID.fullmatch(account_id):
            raise ValueError(f"Invalid account id {account_id!r}")
        if account_id in used:
            raise ValueError(f"Duplicate account id {account_id}")
        used.add(account_id)
        if not isinstance(username, str) or not username.strip():
            raise ValueError(f"Account {account_id}: username is required")
        if not isinstance(secret_env, str) or not VALID_ENV.fullmatch(secret_env):
            raise ValueError(f"Account {account_id}: password_env must be an environment variable name")
        if not isinstance(spaces, list) or not spaces or any(s not in VALID_SPACES for s in spaces):
            raise ValueError(f"Account {account_id}: spaces must contain personal and/or shared")
        if len(spaces) != len(set(spaces)):
            raise ValueError(f"Account {account_id}: duplicate spaces")
        # Require independent shared-space login explicitly if configured; a
        # principal may access both spaces but state remains scoped by account.
        if not os.environ.get(secret_env):
            raise ValueError(f"Account {account_id}: missing password environment variable {secret_env}")
        floors = routing.validate(entry.get("assignment_floors", {}))
        staging = entry.get("staging_person_ids", {})
        if not isinstance(staging, dict) or any(
            k not in VALID_SPACES or type(v) is not int or v <= 0 for k, v in staging.items()
        ):
            raise ValueError(f"Account {account_id}: invalid staging_person_ids")
        otp_env = entry.get("otp_env")
        if otp_env is not None and (not isinstance(otp_env, str) or not VALID_ENV.fullmatch(otp_env)):
            raise ValueError(f"Account {account_id}: invalid otp_env")
        shared_count += int("shared" in spaces)
        result.append(dict(id=account_id, username=username, password_env=secret_env,
                           spaces=spaces, assignment_floors=floors, staging_person_ids=staging, otp_env=otp_env))
    if shared_count > 1:
        raise ValueError("Configure Shared Space for only one account")
    return result


def _without_roster_secrets(accounts: list[dict[str, Any]]) -> dict[str, str]:
    # A denylist, not an allowlist: proxy, CA, timezone and threading variables must survive.
    secrets = {"SPBF_ACCOUNTS_JSON", "SYNOPTICON_NAS__PASSWORD", "SYNOPTICON_NAS__OTP_CODE"}
    for account in accounts:
        secrets.add(account["password_env"])
        if account.get("otp_env"):
            secrets.add(account["otp_env"])
    return {k: v for k, v in os.environ.items() if k not in secrets}


def account_environment(account: dict[str, Any], accounts: list[dict[str, Any]], *,
                        data_root: Path) -> dict[str, str]:
    env = _without_roster_secrets(accounts)
    home = data_root / account["id"]
    home.mkdir(parents=True, exist_ok=True)
    env.update({
        "SPBF_ASSIGNMENT_FLOORS": json.dumps(account.get("assignment_floors", {})),
        "SYNOPTICON_NAS__ACCOUNT": account["username"],
        "SYNOPTICON_NAS__PASSWORD": os.environ[account["password_env"]],
        "SYNOPTICON_NAS__SPACES": json.dumps(account["spaces"]),
        "SYNOPTICON_STORAGE__DATA_DIR": str(home),
        "SYNOPTICON_STORAGE__MODELS_DIR": os.environ.get("SPBF_MODELS_DIR", "/models"),
        "SYNOPTICON_NAS__URL": os.environ.get("SYNOLOGY_URL", ""),
        "SYNOPTICON_NAS__VERIFY_TLS": os.environ.get("SYNOLOGY_VERIFY_TLS", "true"),
    })
    if account.get("otp_env") and os.environ.get(account["otp_env"]):
        env["SYNOPTICON_NAS__OTP_CODE"] = os.environ[account["otp_env"]]
    for sp in VALID_SPACES:
        env.pop(f"SPBF_STAGING_PERSON_{sp.upper()}", None)
    env.pop("SPBF_STAGING_PERSON_ID", None)
    for sp, pid in account.get("staging_person_ids", {}).items():
        env[f"SPBF_STAGING_PERSON_{sp.upper()}"] = str(pid)
    if not env["SYNOPTICON_NAS__URL"]:
        raise ValueError("SYNOLOGY_URL is required")
    return env


def run_pipeline(accounts: list[dict[str, Any]], *, data_root: Path, extract_limit: int) -> None:
    failures = []
    for account in accounts:
        # Each process is isolated by its environment and per-account database.
        # The native writer owns both matching phases for this account.
        commands = [
            ["sync"],
            ["extract", "--limit", str(extract_limit)] if extract_limit else ["extract"],
        ]
        try:
            env = account_environment(account, accounts, data_root=data_root)
            for command in commands:
                LOG.info("account=%s command=%s started", account["id"], command[0])
                subprocess.run([sys.executable, "-m", "synopticon", *command],
                               env=env, check=True)
                LOG.info("account=%s command=%s completed", account["id"], command[0])
            result = subprocess.run(
                [sys.executable, "-m", "spbf.native_review", "run"], env=env, check=False,
            )
            subprocess.run(
                [sys.executable, "-m", "spbf.native_review", "report"],
                env=env, check=True,
            )
            if result.returncode:
                raise RuntimeError("Native review failed")
        except Exception:
            failures.append(account["id"])
            LOG.exception("Account failed: %s", account["id"])
    if failures:
        raise RuntimeError("Failed accounts: " + ", ".join(failures))


OUTLIER_OPTIONS = {
    "min_detection": ("SPBF_OUTLIER_MIN_DETECTION", float, 0, 1),
    "min_cluster_size": ("SPBF_OUTLIER_MIN_CLUSTER_SIZE", int, 2, None),
    "max_similarity": ("SPBF_OUTLIER_MAX_SIMILARITY", float, -1, 1),
    "min_remaining": ("SPBF_OUTLIER_MIN_REMAINING", int, 1, None),
    "min_cohesion": ("SYNOPTICON_CROSSREF__MIN_COHESION", float, -1, 1),
}


def _outlier_overrides(args):
    options = {
        spec[0]: dict.fromkeys(getattr(args, name))
        for name, spec in OUTLIER_OPTIONS.items() if getattr(args, name, None)
    }
    for values in product(*options.values()):
        yield dict(zip(options, map(str, values), strict=True))


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Headless multi-account Synopticon")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("once", "daemon", "accounts", "check", "evaluate", "preview"):
        commands.add_parser(name)
    compare = commands.add_parser("compare-clustering", help="Benchmark local face partitions without writeback")
    compare.add_argument("--edge", type=float, help="Override the configured graph and core similarity floor")
    compare.add_argument("--support", type=float, default=.45, help="Minimum mean similarity to core neighbours")
    compare.add_argument("--pair-floor", type=float, default=.40, help="Minimum similarity to every group member")
    compare.add_argument("--margin", type=float, default=.08, help="Minimum lead over competing groups")
    hybrid = commands.add_parser("compare-hybrid", help="Compare selective subdivision and appearance matching offline")
    hybrid.add_argument("--edges", nargs="+", type=float, default=[.4, .5])
    hybrid.add_argument("--support", type=float, default=.36, help="Minimum mean support from a representative pair")
    hybrid.add_argument("--pair-floor", type=float, default=.30, help="Minimum similarity to each representative")
    hybrid.add_argument("--margin", type=float, default=.06, help="Minimum lead over competing groups")
    hybrid.add_argument("--core-floor", type=float, default=.50, help="Minimum similarity between representatives")
    recovery = commands.add_parser("calibrate-recovery", help="Compare size-qualified identities offline")
    recovery.add_argument("--core-sizes", nargs="+", type=int)
    recovery.add_argument("--min-core", type=int, default=3)
    recovery.add_argument("--min-support", type=int, default=2)
    recovery.add_argument("--min-pixels", type=int, default=24)
    recovery.add_argument("--min-photos", type=int, default=8)
    recovery.add_argument("--min-sharpness", type=float, default=50)
    recovery.add_argument("--min-contrast", type=float, default=15)
    recovery.add_argument("--core-floor", type=float, default=.55)
    recovery.add_argument("--merge-floor", type=float, default=.50)
    recovery.add_argument("--support", type=float, default=.45)
    recovery.add_argument("--margin", type=float, default=.06)
    validity = commands.add_parser("calibrate-validity", help="Compare unknown groups with and without face screening")
    validity.add_argument("--edge", type=float, default=.50)
    validity.add_argument("--support", type=float, default=.36)
    validity.add_argument("--pair-floor", type=float, default=.30)
    validity.add_argument("--core-floor", type=float, default=.50)
    validity.add_argument("--margin", type=float, default=.06)
    validity.add_argument("--min-score", type=float, default=.75)
    validity.add_argument("--min-secondary", type=float, default=.45)
    validity.add_argument("--min-pixels", type=int, default=40)
    validity.add_argument("--min-eye-ratio", type=float, default=.20, help="Eye separation relative to box width")
    validity.add_argument("--max-nose-offset", type=float, default=.35, help="Horizontal nose offset in eye spans")
    validity.add_argument("--allow-single-detector", action="store_true", help="Allow SCRFD-only detections")
    validity.add_argument("--sample-size", type=int, default=60, help="Thumbnail sample per category")
    clusters = commands.add_parser("calibrate-clustering")
    clusters.add_argument("--edges", nargs="+", type=float, default=[.4, .45, .5, .55, .6])
    clusters.add_argument("--review-floors", nargs="+", type=float, default=[.5, .55, .6])
    route_parser = commands.add_parser("calibrate-routing")
    route_parser.add_argument("--floors", nargs="+", type=float, help="confidence thresholds in [0, 1]")
    route_parser.add_argument("--seeds", nargs="+", type=int, help="holdout seeds (default 42)")
    outliers = commands.add_parser("calibrate-outliers", description="Evaluate each threshold combination")
    for name, (_, kind, low, high) in OUTLIER_OPTIONS.items():
        bounds = f"[{low}, {high}]" if high is not None else f">= {low}"
        outliers.add_argument("--" + name.replace("_", "-"), nargs="+", type=kind, help=bounds)
    snapshot = commands.add_parser("face-snapshot", help="read live photo annotations and person metadata")
    snapshot.add_argument("account")
    snapshot.add_argument("space", choices=["personal", "shared"])
    snapshot.add_argument("person_id", type=int)
    snapshot.add_argument("photo_ids", nargs="+", type=int)
    snapshot.add_argument("--target-person-id", type=int, help="audit both groups and require full photo coverage")
    exec_parser = commands.add_parser(
        "exec", help="run one synopticon command that never writes to the NAS, as one account")
    exec_parser.add_argument("account")
    exec_parser.add_argument("child", metavar="command", choices=EXEC_COMMANDS)
    exec_parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "calibrate-recovery":
        args.core_sizes = sorted(set(args.core_sizes or [60, 80, 100, 120]))
        if not 2 <= args.min_support <= args.min_core or args.min_photos < 2:
            parser.error("require at least two photos and 2 <= min-support <= min-core")
        if not 1 <= args.min_pixels <= min(args.core_sizes):
            parser.error("require positive min-pixels no larger than any core size")
        if any(not 0 <= v <= 1 for v in (args.core_floor, args.merge_floor, args.support, args.margin)):
            parser.error("recovery scores must be in [0, 1]")
        if any(not math.isfinite(v) or v < 0 for v in (args.min_contrast, args.min_sharpness)):
            parser.error("require finite nonnegative image quality thresholds")
        options = {k: v for k, v in vars(args).items() if k != "command"}
    if args.command == "calibrate-validity":
        options = {k: v for k, v in vars(args).items() if k != "command"}
        if any(not 0 <= v <= 1 for v in (args.edge, args.min_score, args.min_secondary,
                                          args.min_eye_ratio, args.max_nose_offset, args.core_floor,
                                          args.support, args.pair_floor, args.margin)):
            parser.error("validity scores and ratios must be in [0, 1]")
        if args.pair_floor > args.support:
            parser.error("--pair-floor must not exceed --support")
        if args.min_pixels < 1 or args.sample_size < 0:
            parser.error("invalid minimum size or sample count")
    if args.command in ("compare-clustering", "compare-hybrid"):
        options = {k: v for k, v in vars(args).items() if k != "command"}
        if any(v is not None and not 0 <= v <= 1 for k, v in options.items() if k != "edges") or any(
            not 0 <= v <= 1 for v in options.get("edges", ())
        ):
            parser.error("comparison thresholds must be in [0, 1]")
        if args.pair_floor > args.support:
            parser.error("--pair-floor must not exceed --support")
    if args.command == "calibrate-clustering" and any(
        not 0 <= v <= 1 for v in args.edges + args.review_floors
    ):
        parser.error("clustering thresholds must be in [0, 1]")
    floors = getattr(args, "floors", None)
    if floors and any(not 0 <= f <= 1 for f in floors):
        parser.error("--floors must be in [0, 1]")
    sweep = ["--floors", *map(str, floors)] if floors else []
    if args.command == "calibrate-routing" and args.seeds:
        if min(args.seeds) < 0:
            parser.error("--seeds must be nonnegative")
        sweep.extend(["--seeds", *map(str, dict.fromkeys(args.seeds))])
    if args.command == "calibrate-outliers":
        for name, (_, _, low, high) in OUTLIER_OPTIONS.items():
            for value in getattr(args, name) or ():
                if not (low <= value and (high is None or value <= high)):
                    parser.error(f"invalid value for --{name.replace('_', '-')}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_root = Path(os.environ.get("SPBF_DATA_DIR", "/data")).resolve()
    accounts = load_accounts()
    if args.command in ("exec", "face-snapshot"):
        account = next((a for a in accounts if a["id"] == args.account), None)
        if account is None:
            parser.error(f"unknown account {args.account!r}")
        env = account_environment(account, accounts, data_root=data_root)
        if args.command == "face-snapshot":
            if args.space not in account["spaces"]:
                parser.error("space unavailable for this account")
            if min(args.person_id, *args.photo_ids) <= 0:
                parser.error("expected positive person and photo IDs")
            target = args.target_person_id
            if target is not None and (target <= 0 or target == args.person_id):
                parser.error("expected a distinct positive target person ID")
            return subprocess.run(
                [sys.executable, "-m", "spbf.face_snapshot", args.account, args.space,
                 str(args.person_id), *map(str, args.photo_ids),
                 *([] if target is None else ["--target-person-id", str(target)])],
                env=env, check=False,
            ).returncode
        return subprocess.run([sys.executable, "-m", "synopticon", args.child, *args.args],
                              env=env, check=False).returncode
    if args.command == "accounts":
        for a in accounts:
            print(f"{a['id']}: {a['username']} ({', '.join(a['spaces'])})")
        return 0
    if args.command in ("check", "evaluate", "preview", "calibrate-outliers", "calibrate-routing", "calibrate-clustering", "compare-clustering", "compare-hybrid", "calibrate-validity", "calibrate-recovery"):
        for account in accounts:
            env = account_environment(account, accounts, data_root=data_root)
            if args.command == "check":
                subprocess.run([sys.executable, "-m", "synopticon", "check"],
                               env=env, check=True)
            elif args.command in ("calibrate-validity", "calibrate-recovery"):
                module = "spbf.recovery" if args.command == "calibrate-recovery" else "spbf.face_validity"
                subprocess.run([sys.executable, "-m", module,
                                json.dumps(options)], env=env, check=True)
            elif args.command in ("compare-clustering", "compare-hybrid"):
                module = "spbf.hybrid" if args.command == "compare-hybrid" else "spbf.compare_clustering"
                subprocess.run([sys.executable, "-m", module,
                                json.dumps(options)], env=env, check=True)
            elif args.command == "calibrate-clustering":
                subprocess.run([sys.executable, "-m", "spbf.cluster_calibration",
                                json.dumps([args.edges, args.review_floors])], env=env, check=True)
            elif args.command == "evaluate":
                subprocess.run([sys.executable, "-m", "synopticon", "eval", "holdout"],
                               env=env, check=True)
            elif args.command == "preview":
                subprocess.run([sys.executable, "-m", "spbf.native_review", "preview"],
                               env=env, check=True)
            else:
                for sp in account["spaces"]:
                    for overrides in _outlier_overrides(args):
                        subprocess.run(
                            [sys.executable, "-m", "spbf.native_review",
                             args.command, "--space", sp, *sweep], env=env | overrides, check=True,
                        )
        return 0
    # All downloaded weights live in the persistent models volume. The
    # upstream pipeline can run with SCRFD + ArcFace; YOLO and the other
    # embedders are optional. Only pinned hashes are accepted automatically.
    from synopticon.pipeline.manifest import load_manifest
    model_dir = Path(os.environ.get("SPBF_MODELS_DIR", "/models"))
    required = {"scrfd_10g_bnkps", "glintr100"}
    registered = load_manifest(model_dir)
    if any(k not in registered or not (model_dir / registered[k]["file"]).is_file()
           for k in required):
        if os.environ.get("SPBF_DOWNLOAD_MODELS", "true").lower() not in ("true", "1"):
            raise RuntimeError("Core model weights missing; enable SPBF_DOWNLOAD_MODELS")
        LOG.info("Downloading pinned core recognition models to %s", model_dir)
        env = dict(_without_roster_secrets(accounts), SYNOPTICON_STORAGE__MODELS_DIR=str(model_dir))
        subprocess.run([sys.executable, "-m", "synopticon", "models", "download",
                        "--only", "scrfd_10g_bnkps", "--only", "glintr100"],
                       env=env, check=True)
    interval_hours = _positive_int("SPBF_INTERVAL_HOURS", 24)
    extract_limit = int(os.environ.get("SPBF_EXTRACT_LIMIT", "0"))
    if extract_limit < 0:
        raise ValueError("SPBF_EXTRACT_LIMIT must be >= 0 (0 means all pending photos)")
    while True:
        try:
            run_pipeline(accounts, data_root=data_root, extract_limit=extract_limit)
        except Exception:
            if args.command == "once":
                raise
            LOG.exception("Cycle failed; retrying on the normal schedule")
        if args.command == "once":
            return 0
        LOG.info("cycle complete; next pass in %d hours", interval_hours)
        time.sleep(interval_hours * 3600)


if __name__ == "__main__":
    raise SystemExit(main())
