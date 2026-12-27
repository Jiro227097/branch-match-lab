# Same company. Same phone. Different branch.

[日本語デモ](https://jiro227097.github.io/Jiro227097/?lang=ja#match) · [English demo](https://jiro227097.github.io/Jiro227097/?lang=en#match) · [Linkage code](match.py) · [Jev comparison](jev.py)

**その2行、本当に同じ営業所ですか。** 架空の日本語台帳で、社名の表記ゆれ、支店名の省略、代表電話の共有を再現しました。通常の800件では303件を自動で紐付け、誤結合は0件。ところが欠損や古い連絡先が増えると、117件の自動処理のうち7件が別の営業所に。同じ判定基準を使い続けると、全件を人が確認するより損失が大きくなります。

In case `stress-0112`, company name and phone agree. The top score is 0.940, ahead of the runner-up by 0.744. **The link is wrong.** The address is missing and the phone points to another site. I’d pause automatic linking for this batch, check the source of the missing fields and obtain branch-level identifiers.

## Reproduce locally

The records are generated from scratch with invented names, imaginary cities and phone strings starting with 000. The local study needs Python 3.12 and NumPy. No account or download of a customer list is needed.

```bash
git clone https://github.com/Jiro227097/branch-match-lab.git
cd branch-match-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python -m unittest -v
python match.py --examples 1
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. The last command prints metrics and examples selected by outcome, including the false link above. Omit `--examples` to print only the report.

## How much review is worth paying for?

Each test contains 640 known sites and 160 unlisted sites from 160 companies. Loss charges 25 units for a wrong link, 5 for rejecting a known site and 1 for sending a query to review. A wrong link incurs the 25-unit charge only. Review is assumed to resolve the query correctly. These are illustrative costs.

| Batch | Decision rule | Auto-linked | Wrong links | Review | Rejected | Known rejected | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test | Unique normalized name | 393 | 59 | 33 | 374 | 245 | 2,733 |
| Test | Score only | 274 | 0 | 432 | 94 | 12 | 492 |
| Test | Score + margin | 303 | 0 | 403 | 94 | 12 | **463** |
| Stress | Unique normalized name | 322 | 126 | 84 | 394 | 280 | 4,634 |
| Stress | Score only | 92 | 1 | 601 | 107 | 56 | 906 |
| Stress | Score + margin | 117 | 7 | 576 | 107 | 56 | 1,031 |
| Either | Review everything | 0 | 0 | 800 | 0 | 0 | 800 |

The margin rule allows a lower minimum top score. This saves 29 reviews on the ordinary test. It also admits more false links under stress. Missing addresses rise from 159 to 446 and missing phone numbers from 233 to 548. These are independent synthetic batches, so several conditions change together. Zero observed errors in 303 links says little about rare production failures.

## What the model sees

1. Split by corporate family before generating candidate pairs. Training, validation, test and stress contain 260, 140, 160 and 160 distinct families respectively. Each has four master sites and a fifth unlisted site.
2. Normalize Japanese width, legal forms, branch suffixes, phone punctuation and address notation. Retrieve by name bigram, phone or street. Ignore posting lists larger than 40, order by inverse frequency and retain up to 12 candidates. On the ordinary test this scores 9,584 of 512,000 possible pairs. The correct branch survives for 640/640 known sites, falling to 626/640 under stress.
3. Fit L2-regularized logistic regression on blocked training pairs, including sibling branches. Features measure presence, exact agreement, bigram overlap and name conflicts. The ranking function excludes labels, family IDs and row identifiers from the features.
4. Pick decision thresholds by minimizing loss on 700 validation queries. Auto-link at score ≥ 0.90 and gap to second place ≥ 0.40. Reject below 0.05 or without a candidate. Review the rest. The separately tuned score-only rule needs 0.95 to link. These scores are model outputs with no guarantee of calibration.
5. Report all queries, including retrieval misses. A paired bootstrap resamples whole companies 2,000 times for the cost difference against exact matching, holding the trained model fixed. The unit of linkage is one incoming record against one master. The procedure allows several incoming records to link to a site.

## Optional Jev experiment

Run `python jev.py` to inspect a synthetic request with **zero API calls**. The numbers above come entirely from the local experiment. No live Jev performance is reported.

With `TYPESAFE_API_KEY` set, `python jev.py --live --limit 5` sends up to five potentially billable [TypeSafe](https://api.typesafe.ai/docs) requests. Each asks whether the two records identify the same branch. Only name, address and phone fields accompany the question. The score and gold label stay local. Compare the local score and Jev on the same shuffled sample of top candidates already routed to review. Selection happens before looking at labels. Five pairs exercise the integration and cannot establish model quality.

The adapter requests the yes/no probability for one pair at a time. The default alias is `jev-latest`. A live run logs the resolved model, request digest, elapsed time, token counts and pair scores to a new `jev-run.jsonl`. A completed run reports Brier scores on this selected queue and counts errors at illustrative cutoffs of 0.05 and 0.95. Only a final `complete` row indicates success. No retries or automatic links. Keep logs and keys out of Git. [CI](https://github.com/Jiro227097/branch-match-lab/actions/workflows/benchmark.yml) makes zero provider calls.

This project was developed with AI assistance for implementation, testing, counterexamples and documentation.
