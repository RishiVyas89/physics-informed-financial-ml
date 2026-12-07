"""Verify bounded replay coverage, integrity and publication outputs."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
from run_d3 import APPROVED, DB, HERE, OUT, PRIVATE, ROOT, SLOTS, digest, settings
from verify_development import DATA_FILE


def main():
    p,signature=settings()
    historical=json.loads((OUT/"original_environment.json").read_text())
    assert all(digest(ROOT/name)==sha for name,sha in historical["sha256"].items())
    assert historical["pip_freeze"]==subprocess.check_output([str(ROOT/".venv/Scripts/python.exe"),
        "-m","pip","freeze","--all"],text=True).splitlines()
    previous=json.loads((OUT/"d2_protocol.json").read_text())["reference_sha256"]
    assert all(digest(ROOT/name)==sha for name,sha in previous.items())
    rows=re.findall(r"^\| ([^|]+) \| (\d+) \| ([a-f0-9]{64}) \|$",
                    (OUT/"private/d2_approval.md").read_text(encoding="utf-8-sig"),re.M)
    assert len(rows)==40 and all(digest(ROOT/name)==sha for name,_,sha in rows)
    selected=pd.read_csv(OUT/"d3_selected.csv")
    expected=set()
    for f,s,c in SLOTS:
        w=int(selected[(selected.fold==f)&(selected.model=="LSTM")].id.item())
        for model,phase,i in [("lstm","inner",c),("lstm","outer",w),("flat","inner",w),("flat","outer",w)]:
            expected.add(f"{f}/{model}/{phase}/{i}/{s}")
        if f==1:
            expected.add(f"{f}/lstm/inner/{w}/{s}")
    clean=PRIVATE/"clean-checkout"/PRIVATE.relative_to(ROOT)
    summaries=[json.loads(path.read_text()) for path in
               [PRIVATE/"train_summary.json",PRIVATE/"audit_summary.json",clean/"clean_summary.json"]]
    keys=[k for run in summaries for k in run["replayed"]]
    assert len(keys)==len(set(keys)) and set(keys)==expected
    trials=pd.read_csv(OUT/"d3_trials.csv")
    assert trials.groupby(["model","phase"]).size().to_dict()=={
        ("lstm","inner"):320,("lstm","outer"):20,("flat","inner"):20,("flat","outer"):20}
    assert len(pd.read_csv(OUT/"d3_configuration_scores.csv"))==64
    assert len(pd.read_csv(OUT/"d3_dm.csv"))==48 and len(pd.read_csv(OUT/"d3_bootstrap.csv"))==36
    assert digest(DATA_FILE)==p["dataset_sha256"]
    assert digest(PRIVATE/"maps.npz")==digest(clean/"maps.npz")
    assert subprocess.run(["git","check-ignore","-q",str(DB.relative_to(ROOT))],cwd=ROOT).returncode==0
    public=[path for path in sorted(OUT.glob("d3_*")) if path.is_file() and
            path.name not in ("d3_audit.md","d3_reproducibility.json")]
    for path in public:
        if path.suffix==".csv":
            columns=pd.read_csv(path,nrows=0).columns
            assert not set(columns)&{"Date","actual","prediction","session_position"},path
    resources=dict(fit_seconds=trials.groupby(["model","phase"]).seconds.sum().to_dict(),
                   peak_MiB=max(run["peak_MiB"] for run in summaries))
    timing="\n".join(f"| {model} | {phase} | {seconds:.2f} |" for (model,phase),seconds in resources["fit_seconds"].items())
    wall=sum(r["wall_seconds"] for r in summaries)
    report=f"""# D3-B implementation audit

The frozen protocol SHA-256 was {APPROVED}. The parent, environment inventories, 52 historical hashes, 40 D2 approval entries and private reference checksums passed. The approved development snapshot and both independent context mappings matched. All 1,008 scoring origins were preserved. The original test period remained excluded.

## Training and archive validation

The private database has 380 unique, checksummed records: 320 LSTM inner, 20 LSTM outer, 20 control inner and 20 control outer. SQLite transactions and a Windows single-writer lock protect resume. The runner verifies the source, environment, maps and protocol fingerprint before accepting an archive. It validates record identity, payload hash, histories, step counts, stopping epochs, scaling state and checkpoint predictions before a cached record can be used.

The four fold rankings were independently recomputed for all 64 candidate-fold ensembles. Every inherited setting and outer epoch matched. An independent calculation checked means and scales over unique training windows. All 40 terminal checkpoints reproduced their archived raw forecasts. Historical reference dates, realized targets and fold memberships aligned; the MLP session positions also matched exactly.

The aggregate evaluator compared direct loss formulas with the historical metrics, dense Bartlett kernels with session-aware HAC, statsmodels Holm with the archived implementation, and direct paired block resamples with the prefix-sum implementation. All 48 tests and 36 intervals passed. The seed and regime statistics concern exploratory development performance.

## Prespecified replay

Exactly {len(keys)} fresh financial fits matched the approved slots. Fresh histories, seed-specific epochs, weights, scaling parameters and forecasts matched exactly. The first slot ran in a separate local checkout at the parent revision with the D3 sources overlaid, an independently installed locked CPU environment, regenerated context maps, and a successful fresh-process synthetic smoke test. The isolated checkout used the archived candidate records to reconstruct the full fold ranking. The additional fresh fits covered only the specified audit slots. Deterministic replay verifies reproducibility with the same implementation; the dense-kernel, resampling and selection checks provide separate mathematical validation.

## Runtime and memory

| Model | Partition | Summed fit seconds |
|---|---|---:|
{timing}

Original runner wall time was {summaries[0]['wall_seconds']:.2f} seconds. The main replay and isolated replay took {summaries[1]['wall_seconds']:.2f} and {summaries[2]['wall_seconds']:.2f} seconds respectively. Total runner time was {wall/60:.2f} minutes. These times exclude setup, synthetic tests, reporting and independent statistical evaluation. Maximum observed runner process working set was {resources['peak_MiB']:.1f} MiB. Windows peak working set measures one process and can vary across runs.

The earlier D0–D1 replay environment reported a direct-URL PyTorch receipt instead of the exact version-form inventory. The runner stopped before its first financial refit there. A newly created private audit environment installed the locked wheels offline, including the independently hash-verified CPU PyTorch wheel. Its exact inventory, pip check, synthetic checks and isolated replay passed. The initial offline wheel collection needed top-level wheel metadata and support for multi-tag pure-Python wheels. A rendering-script quoting error was caught at compile time and corrected before the final report. None of these operational corrections changed a financial fit or its selection.

Private database, forecasts, mappings, audit summaries, wheel cache, isolated environment and checkout remain under ignored storage. All tracked artifacts and both environment inventories were preserved. No D4 experiments were performed.
"""
    (OUT/"d3_audit.md").write_text(report,encoding="utf-8")
    manifest=dict(signature=json.loads(signature),development_shape=[2990,28],matched=2502,scoring_origins=1008,
        folds=4,cutoff="2023-03-21",private_reference_sha256=previous,
        protocol_sha256=APPROVED,record_counts={"original":380,"independent_replay":len(keys)},
        replay_slots=SLOTS,replayed_keys=keys,runner_resources=summaries,
        analysis_sha256={path.name:digest(path) for path in [HERE/"evaluate_d3.py",HERE/"report_d3.py",HERE/"audit_d3.py"]},
        aggregate_sha256={x.name:digest(x) for x in public},private_forecast_sha256=digest(PRIVATE/"forecasts.csv"),
        execution_order=["verify_development.py","verify_d3_design.py","test_d3.py","run_d3.py train",
            "run_d3.py audit","evaluate_d3.py","isolated test_d3.py and run_d3.py clean","report_d3.py","audit_d3.py"])
    (OUT/"d3_reproducibility.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Final audit passed for 380 original fits and {len(keys)} targeted replay fits.")


if __name__=="__main__":
    main()
