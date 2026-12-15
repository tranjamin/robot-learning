"""Check a submission folder exactly as the referee will, and print your receipt.

384.195 Robot Learning, Tournament 1.

    python check_submission.py submission            # full check incl. one practice race
    python check_submission.py submission --no-race  # format checks only (seconds)

The referee runs this same check (referee.py check) on every folder it receives.
PASS here means PASS there, unless the files differ: compare the fingerprints
printed here with the ones on the published receipt list.
"""
import argparse
import sys
import time

import numpy as np

from submission import SubmissionError, load_high_policy, load_low_policy, load_submission, submission_sha256

LIMITS_MS = {"high": 5.0, "low": 1.0}   # median inference time (the low level runs 4 ducks x 50 Hz)
FAIL_FACTOR = 3.0                        # wall-clock timing is noisy: warn above the limit, reject above 3x


def _probe(policy, obs_dim, rng):
    probe = np.concatenate([rng.uniform(-1.0, 1.0, size=(256, obs_dim)),
                            np.zeros((1, obs_dim)), np.ones((1, obs_dim)), -np.ones((1, obs_dim))]).astype(np.float32)
    return probe


def _check_net(kind, policy, reload, report, say):
    """Determinism (twice + fresh session, reversed order), finiteness, and inference time."""
    rng = np.random.default_rng(1234)
    probe = _probe(policy, policy.obs_dim, rng)
    a1 = np.stack([policy(o) for o in probe])
    a2 = np.stack([policy(o) for o in probe])
    fresh = reload(policy.path)
    a3 = np.stack([fresh(o) for o in probe[::-1]])[::-1]
    if not (np.array_equal(a1, a2) and np.array_equal(a1, a3)):
        report["errors"].append(f"{kind}.onnx is not deterministic (same observation gave different actions)")
        say(f"[FAIL] {kind}.onnx determinism")
        return False
    if policy.nonfinite_actions:
        report["warnings"].append(f"{kind}.onnx: {policy.nonfinite_actions} of {2 * len(probe)} probe actions "
                                  "contained NaN/inf (the referee replaces them by 0)")
        say(f"[warn] {report['warnings'][-1]}")
    times = []
    for o in probe[:200]:
        t0 = time.perf_counter()
        policy(o)
        times.append(time.perf_counter() - t0)
    median_ms = 1e3 * float(np.median(times))
    report["info"][f"{kind}_median_inference_ms"] = round(median_ms, 4)
    if median_ms > FAIL_FACTOR * LIMITS_MS[kind]:
        report["errors"].append(f"{kind}.onnx: median inference {median_ms:.2f} ms exceeds "
                                f"{FAIL_FACTOR:g} x {LIMITS_MS[kind]} ms")
        say(f"[FAIL] {report['errors'][-1]}")
        return False
    if median_ms > LIMITS_MS[kind]:
        report["warnings"].append(f"{kind}.onnx: median inference {median_ms:.2f} ms is above the {LIMITS_MS[kind]} ms "
                                  f"target (rejected above {FAIL_FACTOR * LIMITS_MS[kind]:g} ms); make the network smaller")
        say(f"[warn] {report['warnings'][-1]}")
    say(f"[ok]   {kind}.onnx: deterministic, stateless, {median_ms:.3f} ms median (target {LIMITS_MS[kind]} ms, "
        f"rejected above {FAIL_FACTOR * LIMITS_MS[kind]:g} ms)")
    return True


def run_checks(folder, smoke_race=True, verbose=True):
    """Returns dict(ok, group, team, sha256, high_sha256, low_sha256, errors, warnings, info). Never raises."""
    report = {"folder": str(folder), "ok": False, "group": None, "team": None, "sha256": None,
              "high_sha256": None, "low_sha256": None, "errors": [], "warnings": [], "info": {}}

    def say(msg):
        if verbose:
            print(msg, flush=True)

    try:
        high, low, team = load_submission(folder)
    except SubmissionError as exc:
        report["errors"].append(str(exc))
        say(f"[FAIL] {exc}")
        return report
    report.update(group=str(team["group"]), team=str(team["team"]), sha256=submission_sha256(high, low),
                  high_sha256=high.sha256, low_sha256=low.sha256)
    say(f"[ok]   format: group {team['group']}, team {team['team']!r}, algorithm {team.get('algorithm')!r}")
    if not _check_net("high", high, load_high_policy, report, say):
        return report
    if not _check_net("low", low, load_low_policy, report, say):
        return report

    if smoke_race:
        from evaluate_tournament import race_once

        run = race_once(high, seed=15, lane=0, low=low)
        me = run["student"]
        adj = f"{me['adjusted_time_s']:.2f} s" if me["adjusted_time_s"] is not None else "--"
        report["info"]["smoke_race"] = {"status": me["status"], "rank": run["rank"], "adjusted_time_s": me["adjusted_time_s"],
                                        "falls": me["falls"]}
        say(f"[ok]   practice race (seed 15, lane 0): {me['status']}, rank {run['rank']}/4, adjusted {adj}, "
            f"falls {me['falls']}")
        if me["status"] != "finish":
            report["warnings"].append("did not finish the practice race (still a valid submission)")
            say(f"[warn] {report['warnings'][-1]}")
    report["ok"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default="submission")
    parser.add_argument("--no-race", action="store_true", help="skip the practice race")
    args = parser.parse_args()
    report = run_checks(args.folder, smoke_race=not args.no_race)
    print()
    if report["ok"]:
        print("PASS: your receipt (compare it with the published receipt list):")
        print(f"    group {report['group']} | team {report['team']}")
        print(f"    high_sha256 {report['high_sha256']}")
        print(f"    low_sha256  {report['low_sha256']}")
        print("Upload high.onnx, low.onnx and team.json unchanged (zip the folder).")
    else:
        print("FAIL: fix the error above; the referee would reject this submission.")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
