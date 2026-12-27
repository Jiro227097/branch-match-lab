"""Branch-level record linkage with explicit review costs. All records are invented."""

import argparse
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from random import Random

import numpy as np


@dataclass(frozen=True)
class Record:
    name: str
    address: str
    phone: str


@dataclass(frozen=True)
class Case:
    query: Record
    gold: int | None  # Index in this split's master, or a genuinely new branch.
    family: str       # Used only for split checks and clustered uncertainty.


@dataclass(frozen=True)
class Data:
    master: tuple[Record, ...]
    cases: tuple[Case, ...]


# Synthetic units of loss. Review is assumed to resolve a query correctly.
LOSS = {"wrong": 25, "missed": 5, "review": 1, "correct": 0}
COUNTS = {"train": 260, "validation": 140, "test": 160, "stress": 160}
LIMIT = 12


@lru_cache(maxsize=1)
def _names():
    names = list(map("".join, itertools.product("碧響風宙紅暁蒼虹月星", "浜野島森波丘橋路港台", "舎工社堂庫屋園房庵船")))
    Random(118).shuffle(names)
    return tuple(names)


def families():
    it = iter(_names())
    return {key: tuple(itertools.islice(it, n)) for key, n in COUNTS.items()}


def synthetic(split, *, repeat_seed=None):
    """Four known sites per family, plus one unlisted site that resembles them."""
    if repeat_seed is None:
        names = families()[split]
        rng = Random(661 + tuple(COUNTS).index(split))
    else:
        # Two disjoint pools from the unused tail, each reused across seeds.
        if split not in ("test", "stress"):
            raise ValueError("Repeats are evaluation only")
        start = sum(COUNTS.values()) + (140 if split == "stress" else 0)
        names = _names()[start:start + 140]
        rng = Random(repeat_seed)
    stress = split == "stress"
    master, cases = [], []
    towns = ["架空" + a + b + "市" for a in "川水雲山陸" for b in "浜野丘港台"]
    sites = ["東口", "西口", "南口", "北口", "中央", "新町", "駅前", "本町"]
    wide = str.maketrans("0123456789-", "０１２３４５６７８９－")

    def number():
        # Intentionally invalid prefix. These strings are never dialed.
        return f"000-{rng.randrange(1000, 10000)}-{rng.randrange(1000, 10000)}"

    def typo(s):
        i = rng.randrange(len(s))
        return s[:i] + rng.choice("亜井多手月") + s[i + 1:]

    for family in names:
        company = family + rng.choice(["ロジ", "運送", "商会", "物流"])
        town, switch = rng.choice(towns), number()
        labels = rng.sample(sites, 5)
        street = f"{town}仮町{rng.randrange(1, 10)}"
        offices = []
        for label in labels:
            addr = street + f"-{rng.randrange(1, 90)}-{rng.randrange(1, 30)}"
            offices.append(Record(company + label + "営業所", addr,
                                  switch if rng.random() < .38 else number()))
        offset = len(master)
        for site in offices[:4]:
            # Some master records only name the parent or its billing address.
            name = company if rng.random() < .24 else site.name
            master.append(Record("株式会社" + name,
                                 offices[0].address if rng.random() < .14 else site.address,
                                 site.phone if rng.random() > .12 else ""))

        for i, site in enumerate(offices):
            name = site.name.replace("営業所", rng.choice(["支店", "店", "営業所", "拠点"]))
            if rng.random() < (.55 if stress else .25):
                name = company
            if rng.random() < .13:
                name = typo(name)
            name = rng.choice(["㈱ ", "(株)", "", "（株）"]) + name
            address = site.address
            if rng.random() < .16:
                address = address.split("-")[0] + f"-{rng.randrange(1, 90)}-1"
            if rng.random() < .22:
                address = address.replace("-", "丁目", 1).replace("-", "番") + "号"
            phone = site.phone
            if rng.random() < (.30 if stress else .08):
                # A stale contact can point to a different branch of the same parent.
                phone = offices[(i + 1) % 4].phone
            if rng.random() < (.56 if stress else .20):
                address = ""
            if rng.random() < (.65 if stress else .28):
                phone = ""
            if stress and rng.random() < .10:
                name = typo(company[:3]) + "配送"
            if rng.random() < .5:
                address, phone = address.translate(wide), phone.translate(wide)
            cases.append(Case(Record(name, address, phone), offset + i if i < 4 else None, family))
    # Shuffle both sides. Row order must never identify related sites or new branches.
    order = list(range(len(master)))
    rng.shuffle(order)
    remap = dict(zip(order, range(len(order))))
    rng.shuffle(cases)
    return Data(tuple(master[i] for i in order),
                tuple(Case(c.query, remap.get(c.gold), c.family) for c in cases))


def normalize(record):
    def clean(text):
        value = unicodedata.normalize("NFKC", text).casefold()
        return re.sub(r"\s+|株式会社|\(株\)", "", value)

    name = re.sub("(営業所|支店|拠点|店)$", "店", clean(record.name))
    address = re.sub("丁目|番地?|[‐‑−]", "-", clean(record.address)).removesuffix("号")
    return Record(name, address, re.sub("[^0-9]", "", clean(record.phone)))


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def blocks(x, *, full_address=True):
    keys = {("name", k) for k in bigrams(x.name)}
    if x.phone:
        keys.add(("phone", x.phone))
    if x.address:
        keys.add(("street", x.address.split("-")[0]))
        if full_address:
            keys.add(("address_full", x.address))
    return keys


class Index:
    """Posting lists, capped by block frequency and ranked by inverse frequency."""

    def __init__(self, master, *, full_address=True):
        self.full_address = full_address
        self.rows = tuple(map(normalize, master))
        self.postings = defaultdict(list)
        for i, row in enumerate(self.rows):
            for k in blocks(row, full_address=full_address):
                self.postings[k].append(i)

    def shortlist(self, query):
        scores = Counter()
        for key in sorted(blocks(query, full_address=self.full_address)):
            ids = self.postings.get(key, ())
            if len(ids) > 40:
                continue
            for i in ids:
                scores[i] += 1 / len(ids)
        return [idx for idx, _ in scores.most_common(LIMIT)]


def features(query, candidate):
    out = []
    for a, b in zip((query.name, query.address, query.phone),
                    (candidate.name, candidate.address, candidate.phone)):
        x, y = bigrams(a), bigrams(b)
        out.extend([bool(a and b), bool(a and a == b), len(x & y) / max(1, len(x | y))])
    left, right = query.name, candidate.name
    out.extend([bool(left and right and left[:3] == right[:3]),
                left.endswith("店") and right.endswith("店") and left[-3:] != right[-3:]])
    return [1., *out]


def candidates(data, *, full_address=True):
    index = Index(data.master, full_address=full_address)
    for case in data.cases:
        row = normalize(case.query)
        yield [(i, features(row, index.rows[i])) for i in index.shortlist(row)]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40., 40.)))


def fit(train, *, full_address=True):
    """L2 logistic regression over blocked pairs, including same-parent negatives."""
    groups = candidates(train, full_address=full_address)
    pairs = [(x, int(i == case.gold)) for case, group in zip(train.cases, groups, strict=True)
             for i, x in group]
    x, y = (np.asarray(a, dtype=float) for a in zip(*pairs))
    coef = np.zeros(x.shape[1])
    penalty = np.diag([0., *([1.] * (len(coef) - 1))])
    for _ in range(60):
        p = sigmoid(x @ coef)
        hessian = (x.T * (p * (1 - p))) @ x + penalty
        step = np.linalg.solve(hessian, x.T @ (p - y) + penalty @ coef)
        coef -= step
        if np.linalg.norm(step) < 1e-8:
            return coef
    raise RuntimeError("Pair scorer failed to converge")


@dataclass(frozen=True)
class Ranking:
    ids: tuple[int, ...]
    score: float
    margin: float


def rank(data, coef, *, full_address=True):
    result = []
    for group in candidates(data, full_address=full_address):
        if not group:
            result.append(Ranking((), 0., 0.))
            continue
        p = sigmoid(np.asarray([x for _, x in group]) @ coef)
        order = np.argsort(-p, kind="stable")
        top = float(p[order[0]])
        second = float(p[order[1]]) if len(order) > 1 else 0.
        result.append(Ranking(tuple(group[i][0] for i in order), top, top - second))
    return result


@dataclass(frozen=True)
class Policy:
    accept: float
    margin: float
    reject_below: float


def decide(ranking, policy):
    if not ranking.ids or ranking.score < policy.reject_below:
        return "reject"
    if ranking.score >= policy.accept and ranking.margin >= policy.margin:
        return "link"
    return "review"


def route(data, rankings, policy, *, conservative=False):
    """Use only information visible at decision time. Defer uncertain rejections too."""
    for case, row in zip(data.cases, rankings, strict=True):
        action = decide(row, policy)
        if conservative:
            address = normalize(case.query).address
            if (action != "link" or not address
                    or address != normalize(data.master[row.ids[0]]).address):
                action = "review"
        yield action


def use_conservative(data):
    """Exploratory batch rule. More than 40% missing after normalization."""
    if not data.cases:
        raise ValueError("Empty batch")
    missing = sum(not normalize(c.query).address for c in data.cases)
    return missing * 5 > len(data.cases) * 2


def route_batch(data, rankings, policy):
    """Experimental policy for an incoming batch. Does not consume gold labels."""
    return route(data, rankings, policy, conservative=use_conservative(data))


def outcomes(data, rankings, policy, *, conservative=False):
    actions = route(data, rankings, policy, conservative=conservative)
    for case, r, action in zip(data.cases, rankings, actions, strict=True):
        if action == "review":
            yield "review"
        elif action == "reject":
            yield "missed" if case.gold is not None else "correct"
        else:
            yield "wrong" if r.ids[0] != case.gold else "correct"


def tune(validation, rankings, use_margin=True):
    grid = itertools.product((.7, .8, .9, .95, .97, .99, 1.01),
                             (0., .02, .05, .1, .2, .4) if use_margin else (0.,),
                             (0., .05, .1, .2, .3, .4))

    def objective(p):
        counts = Counter(outcomes(validation, rankings, p))
        cost = sum(LOSS[k] * n for k, n in counts.items())
        return (cost, counts["wrong"], counts["missed"], -p.accept, -p.margin)

    return min((Policy(*values) for values in grid), key=objective)


def exact(data):
    """Baseline. Auto-link unique exact normalized names and review duplicates."""
    index = defaultdict(list)
    for i, row in enumerate(data.master):
        index[normalize(row).name].append(i)
    rows = []
    for case in data.cases:
        name = normalize(case.query).name
        ids = tuple(index.get(name, ())) if name else ()
        rows.append(Ranking(ids, 1. if ids else 0., float(len(ids) == 1)))
    return rows, Policy(.5, .5, .1)


def measure(data, rows, policy, *, conservative=False):
    actions = Counter(route(data, rows, policy, conservative=conservative))
    results = list(outcomes(data, rows, policy, conservative=conservative))
    links = actions["link"]
    wrong = results.count("wrong")
    known = [(c.gold, r.ids) for c, r in zip(data.cases, rows) if c.gold is not None]
    return dict(queries=len(rows), known=len(known),
                candidate_hits=sum(gold in ids for gold, ids in known),
                pairs=sum(len(r.ids) for r in rows),
                auto=links, wrong=wrong,
                precision=round((links - wrong) / links, 5) if links else None,
                review=actions["review"], rejected=actions["reject"],
                missed=results.count("missed"), cost=sum(LOSS[k] for k in results))


def cost_interval(data, deltas):
    """Paired bootstrap resampling entire companies, conditional on the fitted model."""
    grouped = Counter()
    for case, delta in zip(data.cases, deltas, strict=True):
        grouped[case.family] += int(delta)
    rng = np.random.default_rng(1907)
    samples = rng.choice(list(grouped.values()), size=(2000, len(grouped)), replace=True)
    return np.quantile(samples.sum(axis=1) / len(data.cases), [.025, .975]).round(4).tolist()


@lru_cache(maxsize=2)
def pipeline(*, full_address=True):
    coef = fit(synthetic("train"), full_address=full_address)
    val = synthetic("validation")
    rows = rank(val, coef, full_address=full_address)
    return coef, tune(val, rows, False), tune(val, rows)


def benchmark(split):
    if split not in ("validation", "test", "stress"):
        raise ValueError("Use validation, test or stress")
    coef, simple, policy = pipeline()
    data = synthetic(split)
    rows = rank(data, coef)
    base, rule = exact(data)
    delta = np.subtract([LOSS[k] for k in outcomes(data, rows, policy)],
                        [LOSS[k] for k in outcomes(data, base, rule)])
    return dict(exact=measure(data, base, rule), score_only=measure(data, rows, simple),
                score_and_margin=measure(data, rows, policy),
                all_review_cost=len(rows) * LOSS["review"],
                missing_phone=sum(not c.query.phone for c in data.cases),
                missing_address=sum(not c.query.address for c in data.cases),
                delta_cost_per_query_vs_exact=round(float(delta.mean()), 4),
                paired_family_bootstrap_95=cost_interval(data, delta))


def _sample_input(split, limit):
    if split not in ("validation", "test", "stress") or type(limit) is not int or limit < 0:
        raise ValueError("Invalid split or sample size")
    coef, _, policy = pipeline()
    data = synthetic(split)
    rows = rank(data, coef)
    return data, rows, policy


def review_pairs(split="test", limit=20):
    """Sample the review queue before adding gold labels. Never send truth to a model."""
    data, rows, policy = _sample_input(split, limit)
    ids = [i for i, r in enumerate(rows) if decide(r, policy) == "review"]
    Random(3007).shuffle(ids)
    return _pairs(split, data, rows, ids[:limit])


def _pairs(split, data, rows, ids):
    return [dict(pair_id=f"{split}-{i:04d}", query=asdict(data.cases[i].query),
                 candidate=asdict(data.master[rows[i].ids[0]]), score=rows[i].score,
                 margin=rows[i].margin, truth=rows[i].ids[0] == data.cases[i].gold)
            for i in ids]


def audit_groups(data, rows, policy, strategy):
    """Return ordered groups of equally eligible pre-guard links, without labels."""
    if strategy not in ("uniform", "score", "address"):
        raise ValueError("Unknown audit strategy")
    groups = defaultdict(list)
    for i, (case, row) in enumerate(zip(data.cases, rows, strict=True)):
        if decide(row, policy) != "link":
            continue
        key = 0
        if strategy == "score":
            key = row.score  # Lower scores come first.
        elif strategy == "address":
            key = bool(normalize(case.query).address)  # Missing first.
        groups[key].append(i)
    return [groups[k] for k in sorted(groups)]


def audit_pairs(split="test", limit=20, strategy="uniform", seed=3007):
    """Draw without replacement, randomly breaking ties within each group."""
    data, rows, policy = _sample_input(split, limit)
    groups = audit_groups(data, rows, policy, strategy)
    rng = Random(seed)
    for ids in groups:
        rng.shuffle(ids)
    sample = list(itertools.islice(itertools.chain.from_iterable(groups), limit))
    return _pairs(split, data, rows, sample)


def audit_exposure(data, rows, policy, budget=20):
    """Expected wrong links selected under a fixed budget, before external inference."""
    actions = list(route(data, rows, policy))
    ids = [i for i, a in enumerate(actions) if a == "link"]
    if type(budget) is not int or not 0 < budget <= len(ids):
        raise ValueError("Budget must fit the auto-linked queue")
    missing = {i for i in ids if not normalize(data.cases[i].query).address}
    wrong = {i for i in ids if rows[i].ids[0] != data.cases[i].gold}
    result = dict(approved=len(ids), wrong=len(wrong), missing=len(missing),
                  in_missing=len(wrong & missing), budget=budget)
    for strategy in ("uniform", "address", "score"):
        remaining, expected = budget, 0.
        for group in audit_groups(data, rows, policy, strategy):
            # A random subset of k out of n includes each member with probability k/n.
            k = min(remaining, len(group))
            expected += k * len(wrong.intersection(group)) / len(group)
            remaining -= k
            if remaining == 0:
                break
        result[strategy] = expected
    return result


def street_test(n):
    """Each of n sites appears exactly once. Only the building number differs."""
    if type(n) is not int or n < 1:
        raise ValueError("Invalid street size")
    master = tuple(Record("株式会社星丘商会", f"架空山野市仮町1-{i}-3", "") for i in range(1, n+1))

    def hits(full_address):
        index = Index(master, full_address=full_address)
        return sum(i in index.shortlist(q) for i, q in enumerate(index.rows))

    return [n, hits(False), hits(True)]


def policy_results(data, rows, policy):
    active = use_conservative(data)
    current = measure(data, rows, policy)
    guard = measure(data, rows, policy, conservative=True)
    return dict(current=current, guard=guard, guard_active=active,
                switched=guard if active else current,
                empty=sum(not normalize(c.query).address for c in data.cases))


def experiments():
    """Separate the candidate, batch and monitoring experiments."""
    coef, _, rule = pipeline()
    original, _, old_rule = pipeline(full_address=False)
    groups, queue = {}, {}
    for split in ("test", "stress"):
        data = synthetic(split)
        rows = rank(data, coef)
        snapshot = policy_results(data, rows, rule)
        snapshot["legacy"] = measure(data, rank(data, original, full_address=False), old_rule)
        if split == "stress":
            queue["snapshot"] = audit_exposure(data, rows, rule)
        groups[split] = dict(snapshot=snapshot, repeats=[])
        # The two experiments use separate seeds on the same 140 held-out names.
        for seed in range(2000, 2020):
            batch = synthetic(split, repeat_seed=seed)
            stats = policy_results(batch, rank(batch, coef), rule)
            historical = rank(batch, original, full_address=False)
            stats["legacy"] = measure(batch, historical, old_rule)
            groups[split]["repeats"].append(dict(seed=seed, **stats))
        queue[split] = []
        for seed in range(3100, 3120):
            batch = synthetic(split, repeat_seed=seed)
            stats = audit_exposure(batch, rank(batch, coef), rule)
            queue[split].append(dict(seed=seed, **stats))
    return dict(groups=groups, queue=queue, curves=[street_test(i) for i in range(1, 61)])


def examples(split="test", limit=2):
    """Display examples by outcome. This deliberately stratified set is not a benchmark."""
    data, rows, policy = _sample_input(split, limit)
    counts, result = Counter(), []
    for i, (case, row) in enumerate(zip(data.cases, rows)):
        action = decide(row, policy)
        correct_top = bool(row.ids and row.ids[0] == case.gold)
        outcome = (action, correct_top, case.gold is None)
        if counts[outcome] >= limit:
            continue
        counts[outcome] += 1
        result.append(dict(pair_id=f"{split}-{i:04d}", action=action, query=asdict(case.query),
                           candidates=[asdict(data.master[j]) for j in row.ids[:2]],
                           score=row.score, margin=row.margin, truth=correct_top,
                           unlisted=case.gold is None))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=0, help="Include N examples per outcome")
    args = parser.parse_args()
    _, simple, policy = pipeline()
    report = dict(score_policy=asdict(simple), margin_policy=asdict(policy),
                  validation=benchmark("validation"), test=benchmark("test"), stress=benchmark("stress"))
    report["experiments"] = experiments()
    if args.examples:
        report["examples"] = {s: examples(s, args.examples) for s in ("test", "stress")}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
