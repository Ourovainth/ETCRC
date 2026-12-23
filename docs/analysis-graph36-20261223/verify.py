"""Verify the Graph36 CSV export with Python 3.9+ (standard library only)."""
import csv
import gzip
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = ("qwen3-32b", "qwq-32b", "qwen3-14b")


def read(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return tuple(row[k] for k in ("model", "method", "epoch", "dataset", "question_id", "repeat"))


def check_events(folder, stage, rows):
    expected = {key(r): r for r in rows if r["method"] == "ETCRC"}
    counts = defaultdict(Counter)
    for e in read(folder / (stage + "_etcrc_events.csv.gz")):
        k = key(e)
        assert k in expected
        c = counts[k]
        assert c["legal_events"] == int(e["decision_index"])
        p = float(e["p_S"])
        assert 0 <= p <= 1 and (p > 0.5) == (e["requested_action"] == "S")
        c.update(legal_events=1, requested_S=int(e["requested_action"] == "S"),
                 actual_S=int(e["actual_action"] == "S"), fallbacks=int(e["fallback"]))
        c["max"] = max(c["max"], p)
        c["sum"] += p
    for k, r in expected.items():
        c = counts[k]
        for col in ("legal_events", "requested_S", "actual_S", "fallbacks"):
            assert int(r[col]) == c[col], (k, col)
        if c["legal_events"]:
            assert math.isclose(float(r["mean_p_S"]), c["sum"] / c["legal_events"])
            assert float(r["max_p_S"]) == c["max"]
        else:
            assert not r["mean_p_S"] and not r["max_p_S"]


def check_rounds(folder, stage, rows):
    path = BASE.parent / (stage + "-graph36-20261223") / "rounds.csv"
    if not path.exists():
        print("Skipping external comparison, missing", path.name, stage)
        return
    cols = ["correct", "main_tokens", "probe_tokens", "estimate_tokens", "total_tokens"]
    if stage == "e2":
        cols += ["legal_events", "requested_S", "actual_S"]
    grouped = defaultdict(Counter)
    for r in rows:
        c = grouped[r["method"], r["dataset"], r["repeat"], r["engine_seed"]]
        c.update({col: int(r[col]) for col in cols})
        c.update(answers=1, reviewed_answers=int(r["reviewed"]))
    for r in read(path):
        if r["model"] == folder.name:
            c = grouped.pop((r["method"], r["dataset"], r["repeat"], r["engine_seed"]))
            assert all(int(r[k]) == v for k, v in c.items()), (stage, r, c)
    assert not grouped


def check_online(folder):
    main = list(read(folder / "e1.csv.gz"))
    new = list(read(folder / "e2_new.csv.gz"))
    val = list(read(folder / "validation.csv.gz"))
    assert (len(main), len(new), len(val)) == (14364, 4788, 900)
    rows = main + new + val
    assert len(set(map(key, rows))) == len(rows)
    for r in rows:
        assert r["model"] == folder.name and r["correct"] in ("0", "1")
        assert int(r["total_tokens"]) == sum(int(r[c]) for c in
                                             ("main_tokens", "probe_tokens", "estimate_tokens"))
    check_events(folder, "e1", main)
    check_events(folder, "validation", val)
    check_rounds(folder, "e1", main)
    check_rounds(folder, "e2", new + [r for r in main if r["method"] in ("ETCRC", "Vanilla")])
    scores = {}
    selected = []
    for r in read(folder / "selection.csv"):
        ep = r["epoch"]
        batch = [x for x in val if x["epoch"] == ep]
        assert len(batch) == int(r["validation_answers"]) == 300
        for col in ("correct", "total_tokens"):
            assert sum(int(x[col]) for x in batch) == int(r[col])
        scores[ep] = 20480 * int(r["correct"]) - int(r["total_tokens"])
        assert scores[ep] == int(r["integer_utility"])
        if r["selected"] == "1":
            selected.append(ep)
    assert set(scores) == {"40", "160", "600"}
    assert selected == [max(scores, key=lambda ep: (scores[ep], -int(ep)))]
    assert {r["epoch"] for r in main if r["method"] == "ETCRC"} == set(selected)
    return {r["question_id"] for r in val}


def check_tree(folder, val_ids):
    questions = {r["question_id"]: int(r["roots"]) for r in read(folder / "train_questions.csv")}
    assert len(questions) == 500 and questions.keys().isdisjoint(val_ids)
    roots = {r["root_id"]: r for r in read(folder / "roots.csv")}
    assert Counter(r["question_id"] for r in roots.values()) == Counter(questions)
    nodes = {}
    for i, r in enumerate(read(folder / "nodes.csv.gz")):
        assert int(r["hidden_row"]) == i and r["node_id"] not in nodes
        nodes[r["node_id"]] = r
    edges = {(r["node_id"], r["action"]): r for r in read(folder / "edges.csv.gz")}
    assert set(edges) == {(n, a) for n in nodes for a in "AS"}
    pairs = set()
    for r in read(folder / "paired_actions.csv.gz"):
        n, h = r["node_id"], int(r["h"])
        assert (n, h) not in pairs and nodes[n]["question_id"] == r["question_id"]
        pairs.add((n, h))
        dr = int(r["correct_S"]) - int(r["correct_A"])
        saved = int(r["tokens_A"]) - int(r["tokens_S"])
        assert dr == int(r["delta_correct_S_A"]) and saved == int(r["saved_tokens_A_S"])
        assert math.isclose(dr + saved / 20480, float(r["delta_utility_S_A"]), abs_tol=1e-10)
    assert {n for n, h in pairs if h == 1} == set(nodes)
    losses = {int(r["epoch"]): float(r["preupdate_loss"]) for r in read(folder / "loss.csv")}
    assert set(losses) == set(range(1, 601))
    leaves = list(read(folder / "leaves.csv.gz"))
    for ep in (40, 160, 600):
        mass = Counter()
        total = 0
        for r in leaves:
            root = roots[r["root_id"]]
            assert r["question_id"] == root["question_id"]
            assert int(r["remaining_tokens"]) + int(root["step"]) == int(r["total_tokens"])
            utility = int(r["correct"]) - int(r["remaining_tokens"]) / 20480
            assert math.isclose(float(r["utility"]), utility, abs_tol=1e-10)
            prob = 1
            n = root["node_id"]
            for i, action in enumerate(r["actions"], 1):
                assert n == r[f"node_{i}"]
                p = float(nodes[n][f"train_p_S_e{ep}"])
                prob *= p if action == "S" else 1 - p
                n = edges[n, action]["next_state"]
            mass[r["root_id"]] += prob
            total += prob * utility / questions[r["question_id"]]
        assert set(mass) == set(roots) and all(math.isclose(x, 1) for x in mass.values())
        loss = -total / sum(count > 0 for count in questions.values())
        if ep < 600:
            assert abs(loss - losses[ep + 1]) < 1e-6
    print(folder.name, "OK", len(nodes), "nodes,", len(pairs), "pairs,", len(leaves), "paths")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    for line in (BASE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == expected, name
    for model in MODELS:
        directory = BASE / model
        check_tree(directory, check_online(directory))
