# Same company. Same phone. Different branch.

[日本語デモ](https://jiro227097.github.io/Jiro227097/?lang=ja#match) · [English demo](https://jiro227097.github.io/Jiro227097/?lang=en#match) · [Linkage code](match.py) · [Tests](test_match.py) · [CI runs](https://github.com/Jiro227097/branch-match-lab/actions/workflows/benchmark.yml)

**住所が空欄のまま、自動で結んでいいか。** 架空の日本語台帳で、社名と電話番号がそろっていても別の営業所を選ぶ例を調べました。欠損や古い連絡先が増えた800件では、自動紐付け117件のうち7件が誤り。そこで、住所欠損が多い台帳だけ自動承認に住所の一致も求め、残りは人に戻しました。誤結合は7件から0件に減り、人手確認は576件から710件に増えました。別の乱数で繰り返すと誤結合は残ります。**Jevは実験段階です。掲載値は合成データとローカルモデルによるもので、実APIの判定結果は含みません。**

In synthetic case `stress-0112`, company name and phone agree. The top score is 0.940, ahead of the runner-up by 0.744. **The link is wrong.** A stale phone points to a sibling branch. Reviewing only undecided pairs would miss this mistake. I tested three interventions separately — recovering candidates, changing when to defer, and choosing which already approved links to audit.

## Reproduce locally

Python 3.12 and NumPy suffice. The generator invents businesses, locations and phone strings starting with 000. The commands below make zero inference requests.

```bash
git clone https://github.com/Jiro227097/branch-match-lab.git
cd branch-match-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python -m unittest -v
python match.py --examples 1 > metrics.json
python jev.py --queue address --split stress --limit 20 --seed 3007
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. The study refits the model and writes a report on stdout. The optional examples are selected by outcome. The JSON includes every repeat, the two 800-query snapshots and a candidate recovery curve. CI also saves an offline report.

## 1 · What disappeared before scoring?

I generated companies sharing one name and street, with no phone. Only the building number distinguishes the sites. Each query has an identical record in the master. The question here is whether it reaches the shortlist.

| Sites | Original index | With full address |
| ---: | ---: | ---: |
| 12 | 12 | 12 |
| 40 | 12 | 40 |
| 41 | 0 | 41 |
| 60 | 0 | 60 |

Name bigrams, street and phone feed an inverted index. Keys appearing more than 40 times are skipped. The shortlist keeps at most 12 sites by summed inverse frequency. At 41 sites every shared key disappears. Adding the complete normalized address as a separate key fixes this example. Shared billing addresses still make poor identifiers. The change only expands candidate retrieval. Approval remains a separate decision.

See `experiments.curves` for sizes 1–60 and `experiments.groups.*.snapshot.legacy` for the original index with a separately fitted scorer. Both indexes have the same aggregate results on the two original batches. The new index scores 9,584 of 512,000 possible pairs on the ordinary test. The correct site survives for 640/640 known sites there and 626/640 under stress.

## 2 · How much human review is worth paying for?

Each batch contains 640 known sites and 160 unlisted sites. A wrong link costs 25 units, a known site rejected costs 5 and manual review costs 1. Review is assumed correct. These illustrative losses are mutually exclusive.

| Batch | Decision rule | Auto-linked | Wrong links | Review | Rejected | Known rejected | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test | Unique normalized name | 393 | 59 | 33 | 374 | 245 | 2,733 |
| Test | Score only | 274 | 0 | 432 | 94 | 12 | 492 |
| Test | Score + margin | 303 | 0 | 403 | 94 | 12 | **463** |
| Test | Require address | 278 | 0 | 522 | 0 | 0 | 522 |
| Stress | Unique normalized name | 322 | 126 | 84 | 394 | 280 | 4,634 |
| Stress | Score only | 92 | 1 | 601 | 107 | 56 | 906 |
| Stress | Score + margin | 117 | 7 | 576 | 107 | 56 | 1,031 |
| Stress | Require address | 90 | 0 | 710 | 0 | 0 | **710** |
| Either | Review everything | 0 | 0 | 800 | 0 | 0 | 800 |

1. Split by parent company before generating pairs. Train, validation, test and stress contain 260, 140, 160 and 160 disjoint families. Each has four master sites and a fifth unlisted site.
2. Normalize Japanese text width, legal forms, branch suffixes, phone punctuation and address notation. Fit L2 logistic regression on blocked pairs including plausible but incorrect sibling branches. Features measure field presence, exact agreement, bigram overlap and name conflicts.
3. Minimize loss over 700 validation queries. Link at score ≥ 0.90 with a lead ≥ 0.40 over the runner-up. Reject below 0.05 or without a candidate. Otherwise review. The score-only rule uses 0.95. Model scores have no guarantee of calibration.
4. The experimental `route_batch` switches if **more than 40%** of input addresses are missing after normalization. It then keeps only score-and-margin approvals with matching nonempty addresses. All other records, including potential rejections, go to review. Labels are used for evaluation only.

The stress batch has 446 missing addresses versus 159 on the ordinary batch. Several conditions change together. I chose the switch after seeing these two batches. The boundary experiment below shows why review capacity matters.

### Repeat with unseen company names

Mean loss per 700 queries over 20 seeds (2000–2019), with the model and policies held fixed. Each condition uses 140 previously unused companies. Names repeat across seeds and the generator is shared.

| Condition | Original index + margin | New index + margin | Always require address | Batch switch |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 389.35 | 389.35 | 455.65 | 389.35 |
| Stress | 778.15 | 778.20 | 621.20 | 621.20 |

Across the 20 stress batches, wrong links dropped from 40 to **3**. Inspect `experiments.groups.*.repeats` for `legacy`, `current`, `guard` and `switched`. The top-level paired bootstrap resamples whole companies 2,000 times for the score-and-margin loss difference against exact matching. It holds the fitted model fixed and does not measure uncertainty in the switch.

### Can one blank address overload the review team?

**I would keep the 40% switch in shadow mode.** I took 20 more ordinary batches of 700 and hid addresses at random, leaving every name, phone and label untouched. The 281st blank flips the decision for the whole batch. At that point the switched policy prevents 14 wrong links across the 20 runs, but adds **145.85 reviews per batch** compared with leaving the policy fixed.

| Missing | Policy | Mean loss | Mean reviews | Wrong links across 20 runs |
| --- | --- | ---: | ---: | ---: |
| 280 / 700 | Both | 438.80 | 368.05 | 15 |
| 281 / 700 | Fixed | **439.10** | 368.35 | 15 |
| 281 / 700 | Switch | 515.45 | 514.20 | **1** |

Address loss alone is a poor proxy for stale contacts here. A real decision needs an estimate of the harm per wrong link and a staffed review budget. The two policies break even at about 134 review units per wrong link in this probe, far above the assumed 25. The same 140 test companies repeat across these seeds. This is a sensitivity check, and the counts are not independent business incidents.

<details>
<summary>Reproduce the paired threshold check from this directory</summary>

Save the following as a Python script alongside <code>match.py</code> and run it in the same environment.

```python
from dataclasses import replace
from random import Random
from statistics import mean
from match import synthetic, normalize, pipeline, rank, policy_results

coef, _, rule = pipeline()
runs = []
for seed in range(4100, 4120):
    batch = synthetic("test", repeat_seed=seed)
    ids = [i for i, c in enumerate(batch.cases) if normalize(c.query).address]
    Random(seed + 7000).shuffle(ids)
    cases = list(batch.cases)
    for missing in (280, 281):
        while len(cases) - len(ids) < missing:
            i = ids.pop()
            cases[i] = replace(cases[i], query=replace(cases[i].query, address=""))
        view = replace(batch, cases=tuple(cases))
        res = policy_results(view, rank(view, coef), rule)
        assert res["empty"] == missing
        runs.append(res)

for n in (280, 281):
    for policy in ("current", "switched"):
        rows = [r[policy] for r in runs if r["empty"] == n]
        print(n, policy, mean(r["cost"] for r in rows),
              mean(r["review"] for r in rows), sum(r["wrong"] for r in rows))
```

</details>

## 3 · Which 20 approvals should we audit?

The seven wrong stress links are all among the 27 approvals with missing addresses. None enter the ordinary review queue. I simulated a separate audit of 20 auto-links **before** the conservative policy takes effect.

| Expected wrong links included per audit | Uniform | Missing address first | Lowest score first |
| --- | ---: | ---: | ---: |
| Original stress batch | 1.20 | 5.19 | 4.41 |
| Ordinary repeats | 0.05 | 0.35 | 0.22 |
| Stress repeats | 0.56 | 2.23 | 2.07 |

These numbers measure selection only. No provider has identified an error in this table. Selection uses input fields or scores. For each tied group with k positions available among n links, each member has inclusion probability k/n when k ≤ n. The reported expectation sums these probabilities over the wrong links, using labels only after forming the groups. Each repeat row averages 20 new seeds (3100–3119) on the same held-out names. The small gap between address and score strategies deserves another test. See `experiments.queue`.

### Optional Jev adapter · experimental

[jev.py](jev.py) defaults to a dry run. The default `--queue review` samples undecided pairs. The `uniform`, `address` and `score` queues sample approvals without replacement, shuffling ties with the specified seed. A single sample can differ from its expectation.

Only an explicit `--live` with `TYPESAFE_API_KEY` and a request limit makes potentially billable [TypeSafe](https://api.typesafe.ai/docs) calls. Each request contains the matching question and the synthetic name, address and phone of two records. IDs, model scores and labels stay local. No automatic updates or retries. Keep keys and run logs out of Git.

For live audits, compare wrong links flagged and correct links sent back for review against simple local checks on the same pairs. The proposed Jev flag is a same-branch score below 0.50. The adapter records Brier scores, token usage and latency. Optional `--input-per-million` and `--output-per-million` accept USD rates for a cost estimate. Treat only a final `complete` record as a completed run. A selected queue cannot estimate population-wide accuracy. No live Jev performance is claimed.

AI agents assisted with implementation, tests, counterexamples, execution and documentation.
