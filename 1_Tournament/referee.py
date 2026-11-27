"""Tournament 1 referee: check the submissions, then run the final: the same code you have.

384.195 Robot Learning, Tournament 1.

    python referee.py check  SUBMISSIONS            # validate every folder, publish receipts + seeds
    python referee.py final  SUBMISSIONS            # run all heats, write the official results
    python referee.py heat   SUBMISSIONS --heat 7   # re-run one heat and compare (appeals)
    python referee.py fingerprint                   # hash of the race code (must match the referee's)

SUBMISSIONS holds one folder per group (high.onnx + low.onnx + team.json). Without
--official (which only the course staff's referee kit passes) every result is
labelled a SCRIMMAGE; pass --seed-list 1 2 3 to choose the seeds yourself.

Format (see the handout for the full rules):
    - Every heat has 4 ducks: the 3 groups + the CLEAN reference duck (REF).
      With fewer groups, extra REF ducks fill the lanes; with more, every
      combination of 3 groups races.
    - Lanes rotate by a balanced 4x4 Latin square: in every seed each entrant
      starts once from each lane and each ordered pair of neighbours occurs once.
    - Seeds are derived from the SHA-256 of every valid high.onnx + low.onnx, so nobody
      (including us) can choose them, and anybody can recompute them.
    - Heat points: 1st 4, 2nd 3, 3rd 2, 4th 1; not finished 0; dead heats share.
    - Ties on points: head-to-head among the tied teams, then lower total
      classified time (not finished = 170 s), then sudden-death seeds.
"""
import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from check_submission import run_checks
from env_tournament import LIVERIES, MAX_RACE_S, N_DUCKS, ViennaRace

POINTS = (4, 3, 2, 1)
DNF_TIME_S = 2.0 * MAX_RACE_S
SEEDS_PER_SET = 5
TIEBREAK_ROUNDS = 3
MAX_VOID_RERUNS = 5
# Balanced 4x4 Latin square (Williams design): row = rotation, column = lane, value = entrant slot.
ROTATIONS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
REF = "REF"
SEED_SALT = "384.195 Robot Learning | Tournament 1"


# ---------------------------------------------------------------------------------------------- fingerprint
def _race_code_files():
    files = [HERE / n for n in ("env_tournament.py", "submission.py",
                                "check_submission.py", "referee.py")]
    files += list((HERE / "arena").rglob("*.py"))
    for sub in ("arena/tracks", "arena/events", "arena/assets/robot", "checkpoints"):
        files += [p for p in (HERE / sub).rglob("*") if p.is_file()]
    return sorted({f for f in files if f.is_file() and "__pycache__" not in f.parts})


def code_fingerprint():
    """SHA-256 over every file that decides a race, plus the library versions that run it."""
    import mujoco
    import onnxruntime

    h = hashlib.sha256()
    files = _race_code_files()
    for f in files:
        h.update(f.relative_to(HERE).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return {
        "codebase_sha256": h.hexdigest(),
        "files": len(files),
        "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                     "onnxruntime": onnxruntime.__version__, "numpy": np.__version__},
    }


# ---------------------------------------------------------------------------------------------- intake
def intake(sub_dir, smoke_race=False):
    """Check every submission folder. Returns (reports, valid) with valid sorted by group id."""
    sub_dir = Path(sub_dir)
    if not sub_dir.is_dir():
        raise SystemExit(f"{sub_dir} is not a folder of submissions")
    folders = sorted(p for p in sub_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    reports = []
    for f in folders:
        rep = run_checks(f, smoke_race=smoke_race, verbose=False)
        rep["folder"] = str(f)
        reports.append(rep)
    # Groups may share a low-level policy (e.g. the shipped base_walker.onnx), never a high-level one.
    for key, what in (("group", "group id"), ("sha256", "high.onnx + low.onnx"), ("high_sha256", "high.onnx")):
        seen = {}
        for rep in reports:
            if rep["ok"]:
                seen.setdefault(rep[key], []).append(rep)
        for dup in (v for v in seen.values() if len(v) > 1):
            names = ", ".join(Path(r["folder"]).name for r in dup)
            for rep in dup:
                rep["ok"] = False
                rep["errors"].append(f"identical {what} in folders {names}")
    valid = sorted((r for r in reports if r["ok"]), key=lambda r: r["group"])
    return reports, valid


def derive_seeds(valid, n, tag):
    """n distinct seeds in [0, 10^6) from the SHA-256 of every valid policy (published formula)."""
    material = f"{SEED_SALT} | {tag} | " + ";".join(f"{r['group']}:{r['sha256']}" for r in valid)
    seeds, i = [], 0
    while len(seeds) < n:
        s = int(hashlib.sha256(f"{material} | {i}".encode()).hexdigest()[:8], 16) % 1_000_000
        i += 1
        if s not in seeds:
            seeds.append(s)
    return seeds


def void_seed(seed, rotation, attempt):
    """Replacement seed for a heat voided by a physics failure (published formula)."""
    return int(hashlib.sha256(f"{SEED_SALT} | void | {seed} | {rotation} | {attempt}".encode()).hexdigest()[:8], 16) % 1_000_000


# ---------------------------------------------------------------------------------------------- schedule
def heat_sets(group_ids):
    if not group_ids:
        raise SystemExit("no valid submissions to race")
    if len(group_ids) <= N_DUCKS - 1:
        return [tuple(group_ids)]
    return list(itertools.combinations(group_ids, N_DUCKS - 1))


def set_entrants(groups):
    ents = list(groups) + [REF]
    while len(ents) < N_DUCKS:
        ents.append(f"{REF}{len(ents) - len(groups) + 1}")
    return ents


def make_schedule(sets, seeds, tag, first_id=1):
    heats = []
    for si, groups in enumerate(sets):
        ents = set_entrants(groups)
        for seed in seeds:
            for r, row in enumerate(ROTATIONS):
                heats.append({"heat": first_id + len(heats), "tag": tag, "set": si, "seed": int(seed),
                              "rotation": r, "lanes": [ents[row[lane]] for lane in range(N_DUCKS)]})
    return heats


def entrant_styles(valid):
    """Display name and livery per entrant; a team keeps its colour in every heat. REF is always blue."""
    team_liveries = [LIVERIES[i] for i in (0, 2, 3)]
    names = {r["group"]: f"{r['group']} {r['team']}"[:28] for r in valid}
    liveries = {r["group"]: team_liveries[i % 3] for i, r in enumerate(valid)}
    for extra in ("", "2", "3"):
        names[REF + extra] = f"{REF}{extra} (CLEAN)"
        liveries[REF + extra] = LIVERIES[1]
    return names, liveries


# ---------------------------------------------------------------------------------------------- one heat
_WORKER = {"race": None, "policies": {}}


def _policy(folder):
    """The team in `folder` as a Team(high, low), loaded once per worker process."""
    from env_tournament import Team
    from submission import load_submission

    if folder not in _WORKER["policies"]:
        high, low, team = load_submission(folder)
        _WORKER["policies"][folder] = Team(high=high, low=low, name=str(team["team"]))
    return _WORKER["policies"][folder]


def _nonfinite(racer, reset=False):
    """NaN/inf actions of a team duck (high level + low level); 0 for scripted ducks."""
    if racer.kind == "bot":
        return 0
    objs = [racer.high, racer.walker, getattr(racer.walker, "policy", None)]
    if reset:
        for o in objs:
            if hasattr(o, "nonfinite_actions"):
                o.nonfinite_actions = 0
    return sum(int(getattr(o, "nonfinite_actions", 0)) for o in objs)


def run_heat(job):
    """Race one heat. Deterministic: the same job gives the same result on the same machine."""
    heat, folders, names, liveries, replay_dir, video_path = job
    lineup = ["clean" if e.startswith(REF) else _policy(folders[e]) for e in heat["lanes"]]
    if _WORKER["race"] is None:
        _WORKER["race"] = ViennaRace(lineup, practice_shove=False)
    race = _WORKER["race"]
    race.set_lineup(lineup, names=[names[e] for e in heat["lanes"]], liveries=[liveries[e] for e in heat["lanes"]])
    race.practice_shove = False
    race.record_trace = bool(replay_dir)

    seed, voided, frames = heat["seed"], [], []
    t0 = time.time()
    for attempt in range(MAX_VOID_RERUNS + 1):
        for r in race.racers:
            _nonfinite(r, reset=True)
        race.reset(seed)
        frames = []
        while not race.done:
            race.substep()
            if video_path and race.step_count % 2 == 0:
                frames.append(race.render())
        if not race.unstable:
            break
        voided.append(seed)
        seed = void_seed(heat["seed"], heat["rotation"], attempt)
    entries = race.run()
    for e in entries:
        e["entrant"] = heat["lanes"][e["lane"]]
        e["nonfinite_actions"] = _nonfinite(race.racers[e["lane"]])
    void = race.unstable
    classify(entries, void)
    if replay_dir and not void:
        race.export_visualizer_trace(replay_dir, label=f"Tournament 1 final, heat {heat['heat']} (seed {seed})")
    if video_path and frames:
        import imageio.v2 as imageio

        imageio.mimsave(video_path, frames, fps=25)
    return {**heat, "seed_used": int(seed), "voided_seeds": voided, "void": bool(void),
            "wall_s": round(time.time() - t0, 1), "entries": entries}


def classify(entries, void=False):
    """Heat positions and points, with dead heats: equal adjusted time (finishers) or equal distance (others)."""
    def key(e):
        if e["status"] == "finish":
            return (0, round(e["adjusted_time_s"], 6))
        return (1, -round(e["progress_m"], 6))

    order = sorted(entries, key=key)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and key(order[j + 1]) == key(order[i]):
            j += 1
        for e in order[i : j + 1]:
            fin = e["status"] == "finish"
            e["position"] = i + 1
            e["dead_heat"] = j > i
            e["points"] = 0.0 if (void or not fin) else float(np.mean(POINTS[i : j + 1]))
            e["classified_time_s"] = e["adjusted_time_s"] if fin else DNF_TIME_S
        i = j + 1
    return entries


# ---------------------------------------------------------------------------------------------- standings
def _tally(heats, ids):
    t = {g: {"points": 0.0, "heats": 0, "wins": 0, "finishes": 0, "time_s": 0.0, "falls": 0,
             "takedowns": 0, "lane_s": 0.0, "contacts": 0, "nonfinite": 0} for g in ids}
    for h in heats:
        if h["void"]:
            continue
        for e in h["entries"]:
            s = t.get(e["entrant"])
            if s is None:
                continue
            s["heats"] += 1
            s["points"] += e["points"]
            s["wins"] += int(e["position"] == 1 and e["status"] == "finish")
            s["finishes"] += int(e["status"] == "finish")
            s["time_s"] += e["classified_time_s"]
            s["falls"] += e["falls"]
            s["takedowns"] += e["takedowns"]
            s["lane_s"] += e["lane_violation_s"]
            s["contacts"] += e["contacts"]
            s["nonfinite"] += e["nonfinite_actions"]
    return t


def _h2h(heats, cluster):
    """Head-to-head score inside a tied cluster: +1 per tied team beaten in a heat, +0.5 per dead heat."""
    score = {g: 0.0 for g in cluster}
    for h in heats:
        if h["void"]:
            continue
        pos = {e["entrant"]: e["position"] for e in h["entries"] if e["entrant"] in cluster}
        for a, b in itertools.permutations(pos, 2):
            score[a] += 1.0 if pos[a] < pos[b] else (0.5 if pos[a] == pos[b] else 0.0)
    return score


def _order(heat_rounds, ids):
    """Rank ids by the rules; heat_rounds[0] is the main event, later items are sudden-death rounds.

    Returns (sorted ids, sort keys, unresolved ties as a list of clusters)."""
    main = heat_rounds[0]
    tally = _tally(main, ids)
    by_points = {}
    for g in ids:
        by_points.setdefault(tally[g]["points"], []).append(g)
    keys = {}
    for cluster in by_points.values():
        h2h = _h2h(main, cluster)
        for g in cluster:
            k = [-tally[g]["points"], -h2h[g], round(tally[g]["time_s"], 6)]
            for rnd in heat_rounds[1:]:
                tr = _tally(rnd, cluster)
                hr = _h2h(rnd, cluster)
                k += [-tr[g]["points"], -hr[g], round(tr[g]["time_s"], 6)]
            keys[g] = tuple(k)
    ordered = sorted(ids, key=lambda g: (keys[g], g))
    ties = {}
    for g in ordered:
        ties.setdefault(keys[g], []).append(g)
    return ordered, keys, [c for c in ties.values() if len(c) > 1]


# ---------------------------------------------------------------------------------------------- runner
def run_heats(heats, folders, names, liveries, out_dir, workers, replays, videos, label=""):
    jobs = []
    for h in heats:
        tag = f"heat_{h['heat']:03d}"
        replay = str(out_dir / "replays" / tag) if replays else None
        video = str(out_dir / "videos" / f"{tag}.mp4") if videos else None
        if video:
            (out_dir / "videos").mkdir(parents=True, exist_ok=True)
        jobs.append((h, folders, names, liveries, replay, video))
    results = []
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import get_context

        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for res in pool.imap_unordered(run_heat, jobs):
                results.append(res)
                _print_heat_line(res, len(jobs), len(results), label)
    else:
        for job in jobs:
            res = run_heat(job)
            results.append(res)
            _print_heat_line(res, len(jobs), len(results), label)
    return sorted(results, key=lambda r: r["heat"])


def _print_heat_line(res, total, done, label):
    order = sorted(res["entries"], key=lambda e: e["position"])
    txt = "  ".join(f"{e['position']}.{e['entrant']}"
                    f"({e['adjusted_time_s']:.2f}s)" if e["status"] == "finish" else f"{e['position']}.{e['entrant']}(DNF)"
                    for e in order)
    flag = " VOID" if res["void"] else (f" [re-seeded {res['voided_seeds']}]" if res["voided_seeds"] else "")
    print(f"[{done:3d}/{total}] {label}heat {res['heat']:3d} seed {res['seed']:6d} rot {res['rotation']}: {txt}{flag}",
          flush=True)


def _fmt_t(x):
    return "--" if x is None else f"{x:.2f}"


def write_leaderboard(path, result):
    L = []
    off = "OFFICIAL RESULT" if result["official"] else "SCRIMMAGE, not an official result"
    L.append(f"# Tournament 1: Final standings ({off})\n")
    L.append(f"- Generated: {result['generated']}")
    L.append(f"- Race code fingerprint: `{result['fingerprint']['codebase_sha256']}` "
             f"(mujoco {result['fingerprint']['versions']['mujoco']}, onnxruntime {result['fingerprint']['versions']['onnxruntime']})")
    L.append(f"- Seeds: {', '.join(map(str, result['seeds']))}; heats: {len(result['heats'])}; "
             f"points 4-3-2-1, not finished 0\n")
    L.append("| Place | Group | Team | Points | Wins | Finishes | Total time (s) | Falls | Takedowns caused | Out-of-lane (s) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in result["standings"]:
        s = row["stats"]
        L.append(f"| {row['place']} | {row['group']} | {row['team']} | {s['points']:g} | {s['wins']} | "
                 f"{s['finishes']}/{s['heats']} | {s['time_s']:.2f} | {s['falls']} | {s['takedowns']} | {s['lane_s']:.2f} |")
    for row in result["reference"]:
        s = row["stats"]
        L.append(f"| (ref) | {row['group']} | CLEAN reference duck, not ranked | {s['points']:g} | {s['wins']} | "
                 f"{s['finishes']}/{s['heats']} | {s['time_s']:.2f} | {s['falls']} | {s['takedowns']} | {s['lane_s']:.2f} |")
    for row in result["not_classified"]:
        L.append(f"| {row['place']} | {row['group']} | {row['team']} | {row['reason']} | | | | | | |")
    if result["tiebreak_rounds"]:
        L.append(f"\nSudden-death rounds run: {len(result['tiebreak_rounds'])}.")
    if result["shared_places"]:
        L.append(f"\nShared places after all tie-breaks: {result['shared_places']}.")
    L.append("\n## Heats\n")
    L.append("| Heat | Seed | Rot. | Lane 0 | Lane 1 | Lane 2 | Lane 3 | Result (position. entrant adjusted time) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for h in result["heats"] + [h for rnd in result["tiebreak_rounds"] for h in rnd]:
        order = sorted(h["entries"], key=lambda e: e["position"])
        res = ", ".join(f"{e['position']}. {e['entrant']} {_fmt_t(e['adjusted_time_s']) if e['status'] == 'finish' else 'DNF ' + e['status']}"
                        + (" (dead heat)" if e["dead_heat"] else "") for e in order)
        seed = f"{h['seed_used']}" + (f" (void {h['voided_seeds']})" if h["voided_seeds"] else "")
        L.append(f"| {h['heat']}{' TB' if h['tag'] != 'final' else ''} | {seed} | {h['rotation']} | "
                 + " | ".join(h["lanes"]) + f" | {'VOID' if h['void'] else res} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def cmd_check(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports, valid = intake(args.submissions, smoke_race=not args.no_race)
    fp = code_fingerprint()
    seeds = (args.seed_list or derive_seeds(valid, args.seeds, "final")) if valid else []
    sets = heat_sets([r["group"] for r in valid]) if valid else []
    heats = make_schedule(sets, seeds, "final") if valid else []
    rec = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "fingerprint": fp, "official": bool(args.official and not args.seed_list),
           "seeds": seeds, "n_heats": len(heats), "reports": reports}
    (out / "receipts.json").write_text(json.dumps(rec, indent=2) + "\n")
    L = ["# Tournament 1: Submission receipts\n",
         f"Race code fingerprint: `{fp['codebase_sha256']}`\n",
         "| Folder | Group | Team | Status | high_sha256 | low_sha256 | Notes |", "|---|---|---|---|---|---|---|"]
    for r in reports:
        notes = "; ".join(r["errors"] + r["warnings"])
        L.append(f"| {Path(r['folder']).name} | {r['group'] or '?'} | {r['team'] or '?'} | "
                 f"{'PASS' if r['ok'] else 'FAIL'} | `{r['high_sha256'] or '-'}` | `{r['low_sha256'] or '-'}` | {notes} |")
    L.append(f"\nFinal seeds (derived from the PASS hashes above): {', '.join(map(str, seeds))}; {len(heats)} heats.")
    (out / "receipts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nWrote {out / 'receipts.md'} and {out / 'receipts.json'}")
    return 0 if valid else 1


def cmd_final(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports, valid = intake(args.submissions)
    receipts = out / "receipts.json"
    if receipts.exists() and not args.force:
        published = {(r["group"], r["sha256"]) for r in json.loads(receipts.read_text())["reports"] if r["ok"]}
        now = {(r["group"], r["sha256"]) for r in valid}
        if published != now:
            raise SystemExit("Submissions differ from the published receipts.json; re-run `check` "
                             "(and re-publish) or pass --force.")
    official = bool(args.official and not args.seed_list)
    seeds = args.seed_list or derive_seeds(valid, args.seeds, "final")
    ids = [r["group"] for r in valid]
    folders = {r["group"]: r["folder"] for r in valid}
    names, liveries = entrant_styles(valid)
    sets = heat_sets(ids)
    heats = make_schedule(sets, seeds, "final")
    print(f"{'OFFICIAL' if official else 'SCRIMMAGE'} final: {len(ids)} groups {ids}, seeds {seeds}, "
          f"{len(heats)} heats on {args.workers} workers\n", flush=True)
    t0 = time.time()
    results = run_heats(heats, folders, names, liveries, out, args.workers, args.replays, args.videos)

    rounds = [results]
    disq = set(args.disqualify or [])
    ranked = [g for g in ids if g not in disq]
    ordered, keys, ties = _order(rounds, ranked)
    tb_rounds = []
    while ties and len(tb_rounds) < TIEBREAK_ROUNDS:
        k = len(tb_rounds) + 1
        tied = sorted({g for c in ties for g in c})
        print(f"\nTie after all criteria between {ties}; sudden-death round {k}", flush=True)
        tb_seeds = derive_seeds(valid, 1, f"tiebreak-{k}") if not args.seed_list else [s + 1000 * k for s in seeds[:1]]
        tb_sets = [s for s in sets if any(g in s for g in tied)]
        tb_heats = make_schedule(tb_sets, tb_seeds, f"tiebreak-{k}", first_id=1001 + 100 * (k - 1))
        tb = run_heats(tb_heats, folders, names, liveries, out, args.workers, args.replays, False, label=f"TB{k} ")
        tb_rounds.append(tb)
        rounds.append(tb)
        ordered, keys, ties = _order(rounds, ranked)

    tally = _tally(results, ids + sorted({e for h in results for e in h["lanes"] if e.startswith(REF)}))
    standings = []
    for g in ordered:
        place = 1 + sum(1 for o in ordered if keys[o] < keys[g])
        rep = next(r for r in valid if r["group"] == g)
        standings.append({"place": place, "group": g, "team": rep["team"], "high_sha256": rep["high_sha256"],
                          "low_sha256": rep["low_sha256"],
                          "stats": tally[g], "sort_key": list(keys[g])})
    n = len(standings)
    not_classified = [{"place": n + 1, "group": g, "team": next(r["team"] for r in valid if r["group"] == g),
                       "reason": "disqualified"} for g in ids if g in disq]
    not_classified += [{"place": n + 1 + len(disq), "group": r["group"] or Path(r["folder"]).name, "team": r["team"] or "?",
                        "reason": "DNS (failed check: " + "; ".join(r["errors"]) + ")"} for r in reports if not r["ok"]]
    reference = [{"group": e, "stats": tally[e]} for e in tally if e.startswith(REF)]
    result = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "official": official,
        "fingerprint": code_fingerprint(),
        "rules": {"points": POINTS, "dnf_time_s": DNF_TIME_S, "rotations": ROTATIONS, "seeds_per_set": len(seeds),
                  "tiebreak": ["points", "head-to-head among tied", "total classified time", "sudden-death rounds"]},
        "receipts": [{k: r[k] for k in ("folder", "group", "team", "high_sha256", "low_sha256", "ok", "errors")}
                     for r in reports],
        "seeds": seeds,
        "standings": standings,
        "reference": reference,
        "not_classified": not_classified,
        "shared_places": ties,
        "heats": results,
        "tiebreak_rounds": tb_rounds,
        "wall_s": round(time.time() - t0, 1),
    }
    (out / "final_results.json").write_text(json.dumps(result, indent=2) + "\n")
    write_leaderboard(out / "leaderboard.md", result)
    print("\n" + (out / "leaderboard.md").read_text(encoding="utf-8").split("\n## Heats")[0])
    print(f"Wrote {out / 'leaderboard.md'} and {out / 'final_results.json'} ({result['wall_s']} s)")
    return 0


def cmd_heat(args):
    out = Path(args.out)
    path = out / "final_results.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; run `final` first")
    result = json.loads(path.read_text())
    recorded = next((h for h in result["heats"] + [h for r in result["tiebreak_rounds"] for h in r]
                     if h["heat"] == args.heat), None)
    if recorded is None:
        raise SystemExit(f"heat {args.heat} not in {path}")
    _, valid = intake(args.submissions)
    folders = {r["group"]: r["folder"] for r in valid}
    names, liveries = entrant_styles(valid)
    heat = {k: recorded[k] for k in ("heat", "tag", "set", "seed", "rotation", "lanes")}
    replay = str(out / "replays" / f"heat_{args.heat:03d}") if args.replay else None
    video = str(out / f"heat_{args.heat:03d}.mp4") if args.video else None
    res = run_heat((heat, folders, names, liveries, replay, video))
    _print_heat_line(res, 1, 1, "re-run ")
    strip = lambda h: [(e["entrant"], e["status"], e["time_s"], round(e["penalty_s"], 9), e["position"]) for e in h["entries"]]
    same = strip(res) == strip(recorded)
    print("REPRODUCED: identical to the recorded result." if same else
          "DIFFERENT from the recorded result (different machine/libraries or changed files?)")
    if replay:
        print(f"Replay written to {replay}")
    return 0 if same else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "final", "heat"):
        p = sub.add_parser(name)
        p.add_argument("submissions", help="folder with one sub-folder per group")
        p.add_argument("--out", default="results")
        if name in ("check", "final"):
            p.add_argument("--seeds", type=int, default=SEEDS_PER_SET, help="seeds per heat set (official: 5)")
            p.add_argument("--seed-list", type=int, nargs="+", default=None, help="hand-picked seeds (scrimmage)")
            p.add_argument("--official", action="store_true", help="course staff only: label the result official")
        if name == "check":
            p.add_argument("--no-race", action="store_true", help="skip the practice smoke race per submission")
        if name == "final":
            p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
            p.add_argument("--replays", action="store_true", help="export every heat for the 3D visualizer")
            p.add_argument("--videos", action="store_true", help="render an .mp4 per heat (slow)")
            p.add_argument("--disqualify", nargs="+", default=None, help="group ids excluded from the ranking")
            p.add_argument("--force", action="store_true", help="run even if submissions differ from receipts.json")
        if name == "heat":
            p.add_argument("--heat", type=int, required=True)
            p.add_argument("--replay", action="store_true")
            p.add_argument("--video", action="store_true")
    sub.add_parser("fingerprint")
    args = parser.parse_args()
    if args.cmd == "fingerprint":
        fp = code_fingerprint()
        print(json.dumps(fp, indent=2))
        return 0
    return {"check": cmd_check, "final": cmd_final, "heat": cmd_heat}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
