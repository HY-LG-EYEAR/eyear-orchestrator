"""에이전트 4개 모델 후보 비교 실험 — 채택 모델(train.py)을 고른 근거를 재현한다.

    python -m dataset.compare                         # 기본: 32가구 × 28일, seed 7 → runs/compare/h32_d28/
    python -m dataset.compare --agents noise,lighting # 일부 에이전트만

절차
1. dataset.simulate로 데이터 생성 (train.py와 같은 seed·크기 → 같은 데이터, SHA-256 지문으로 확인 가능).
2. 가구 단위 분할: 앞 75% 학습, 뒤 25% 테스트. 테스트 가구는 성능 보고에만 쓴다.
3. 후보: 공통 9개 계열(회귀 과제는 회귀판, 분류 과제는 분류판) + 규칙 baseline
   + 이전 버전(v0.1) 설정 + 분류 전용 참고 후보(LDA, GaussianNB).
4. 학습 가구 안에서 가구 단위 4겹 교차검증(GroupKFold) → 검증 점수(평균, 표준편차, 겹별 값).
5. 학습 가구 전체로 다시 학습 → 학습 시간, 학습·테스트 점수, 파일 크기, 예측 시간.
6. 탈락 없음: 크기·시간 제한 없이 모든 후보를 끝까지 측정해 기록한다. 선택 근거는 docs/model-selection.md.
결과: results.json(전체), results.csv(한 행 = 후보 하나), tables.md(에이전트별 표), log.txt, models/(후보별 joblib).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dataset import train as T
from dataset.simulate import simulate
from orchestrator import features as F

ROOT = Path(__file__).resolve().parent.parent
N_FOLDS = T.N_FOLDS
LATENCY_CALLS = 300
prep = T.prep


def candidates(is_clf: bool) -> dict:
    """공통 후보 9개 계열. 설정은 고정(튜닝 없음), 트리 계열은 깊이·잎 크기 제한."""
    tree = dict(max_depth=12, min_samples_leaf=20, random_state=0)
    forest = dict(n_estimators=100, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=0)
    hgb = dict(max_iter=200, learning_rate=0.05, random_state=0)
    mlp = dict(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=0)
    if is_clf:
        return {
            "linear": lambda: make_pipeline(*prep(), LogisticRegression(C=np.inf, max_iter=5000)),
            "linear_l2": lambda: make_pipeline(*prep(), LogisticRegression(C=1.0, max_iter=5000)),
            "linear_elasticnet": lambda: make_pipeline(*prep(), LogisticRegression(
                solver="saga", l1_ratio=0.5, C=1.0, max_iter=2000, tol=1e-3)),
            "poly2_linear": lambda: make_pipeline(*prep(), PolynomialFeatures(2, include_bias=False),
                                                  StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
            "decision_tree": lambda: make_pipeline(*prep(), DecisionTreeClassifier(**tree)),
            "random_forest": lambda: make_pipeline(*prep(), RandomForestClassifier(**forest)),
            "extra_trees": lambda: make_pipeline(*prep(), ExtraTreesClassifier(**forest)),
            "hist_gradient_boosting": lambda: make_pipeline(*prep(), HistGradientBoostingClassifier(**hgb)),
            "mlp": lambda: make_pipeline(*prep(), MLPClassifier(**mlp)),
        }
    return {
        "linear": lambda: make_pipeline(*prep(), LinearRegression()),
        "linear_l2": lambda: make_pipeline(*prep(), Ridge(alpha=1.0)),
        "linear_elasticnet": lambda: make_pipeline(*prep(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)),
        "poly2_linear": lambda: make_pipeline(*prep(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                              Ridge(alpha=1.0)),
        "decision_tree": lambda: make_pipeline(*prep(), DecisionTreeRegressor(**tree)),
        "random_forest": lambda: make_pipeline(*prep(), RandomForestRegressor(**forest)),
        "extra_trees": lambda: make_pipeline(*prep(), ExtraTreesRegressor(**forest)),
        "hist_gradient_boosting": lambda: make_pipeline(*prep(), HistGradientBoostingRegressor(**hgb)),
        "mlp": lambda: make_pipeline(*prep(), MLPRegressor(**mlp)),
    }


def clf_only_reference() -> dict:
    """분류 전용 참고 후보: 회귀판이 없어 공통 후보가 아니므로 기록만 한다."""
    return {"ref_lda": lambda: make_pipeline(*prep(), LinearDiscriminantAnalysis()),
            "ref_gaussian_nb": lambda: make_pipeline(*prep(), GaussianNB())}


def previous_v01(agent: str) -> dict:
    """이전 버전(v0.1) train.py의 후보 설정 그대로. *_deployed가 v0.1에서 배포됐던 모델."""
    hgb = dict(max_iter=200, learning_rate=0.05, random_state=0)
    logreg = lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                                   LogisticRegression(C=1.0, max_iter=2000))
    return {
        "cleaning": {
            "v0.1_hgb_deployed": lambda: HistGradientBoostingRegressor(
                **hgb, monotonic_cst=[1, 1] + [0] * (len(F.CLEAN_FEATURES) - 2)),
            "v0.1_ridge": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=24.0), Ridge(alpha=1.0)),
        },
        "noise": {"v0.1_logreg_deployed": logreg, "v0.1_hgb": lambda: HistGradientBoostingClassifier(**hgb)},
        "temperature": {
            "v0.1_ridge_deployed": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                                                         Ridge(alpha=1.0)),
            "v0.1_hgb": lambda: HistGradientBoostingRegressor(**hgb),
        },
        "lighting": {"v0.1_logreg_deployed": logreg, "v0.1_hgb": lambda: HistGradientBoostingClassifier(**hgb)},
    }[agent]


def metrics(y, pred, is_clf):
    return T.metrics(y, pred, is_clf, digits=None)


def single_thread(model):
    """예측 시간은 실제 서비스처럼 단일 스레드로 잰다(포레스트의 n_jobs=-1 해제)."""
    for _, step in getattr(model, "steps", [(None, model)]):
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1
    return model


def _time_calls(fn, X, idx):
    for i in idx[:20]:  # 워밍업
        fn(X[i:i + 1])
    ts = []
    for i in idx:
        t = time.perf_counter()
        fn(X[i:i + 1])
        ts.append((time.perf_counter() - t) * 1000)
    return ts


def latency(model, X, is_clf, rng) -> dict:
    """예측 시간 두 가지.
    - model_only: 전처리를 미리 해 둔 행에 최종 모델만 예측 (모델 간 비교용).
    - pipeline: 전처리 포함 전체 (서비스에서 실제로 걸리는 시간, 참고값)."""
    idx = rng.integers(0, len(X), LATENCY_CALLS)
    steps = getattr(model, "steps", None)
    final = steps[-1][1] if steps else model
    Xp = model[:-1].transform(X) if steps and len(steps) > 1 else X
    fin = (lambda x: final.predict_proba(x)[:, 1]) if is_clf else final.predict
    full = (lambda x: model.predict_proba(x)[:, 1]) if is_clf else model.predict
    mo = _time_calls(fin, Xp, idx)
    pl = _time_calls(full, X, idx[:100])
    b = rng.integers(0, len(X), 1000)
    t = time.perf_counter()
    fin(Xp[b])
    batch_us = (time.perf_counter() - t) * 1e6 / len(b)
    return {"predict_1row_ms_mean": float(np.mean(mo)), "predict_1row_ms_median": float(np.median(mo)),
            "predict_1row_ms_p95": float(np.percentile(mo, 95)), "predict_batch_us_per_row": float(batch_us),
            "pipeline_1row_ms_mean": float(np.mean(pl)), "pipeline_1row_ms_median": float(np.median(pl))}


def run_candidate(name, make, X, y, groups, tr, te, is_clf, model_dir, rng, log, kind):
    rec = {"candidate": name, "kind": kind}
    key = "log_loss" if is_clf else "mae"
    # 1) 학습 가구 안 가구 단위 교차검증
    Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
    fold_scores, fold_times = [], []
    for a, b in GroupKFold(n_splits=N_FOLDS).split(Xtr, ytr, gtr):
        m = make()
        t = time.perf_counter()
        m.fit(Xtr[a], ytr[a])
        fold_times.append(time.perf_counter() - t)
        fold_scores.append(metrics(ytr[b], T.predict(m, Xtr[b], is_clf), is_clf))
    rec["cv"] = {k: {"mean": float(np.mean([s[k] for s in fold_scores])),
                     "std": float(np.std([s[k] for s in fold_scores])),
                     "folds": [s[k] for s in fold_scores]} for k in fold_scores[0]}
    rec["cv_fit_seconds_mean"] = float(np.mean(fold_times))
    # 2) 학습 가구 전체로 최종 학습
    m = make()
    t = time.perf_counter()
    m.fit(Xtr, ytr)
    rec["fit_seconds"] = float(time.perf_counter() - t)
    single_thread(m)
    rec["train"] = metrics(ytr, T.predict(m, Xtr, is_clf), is_clf)
    rec["test"] = metrics(y[te], T.predict(m, X[te], is_clf), is_clf)
    rec["gap_test_minus_train_" + key] = rec["test"][key] - rec["train"][key]
    path = model_dir / f"{name}.joblib"
    joblib.dump({"model": m, "kind": name}, path, compress=3)  # train.py와 같은 압축
    rec["file_mb"] = path.stat().st_size / 1e6
    rec.update(latency(m, X[te], is_clf, rng))
    rec["params"] = {k: repr(v) for k, v in m.get_params(deep=True).items()
                     if ("__" in k or not hasattr(m, "steps")) and not k.endswith("memory")}
    log(f"  {name:24s} cv {key} {rec['cv'][key]['mean']:.4f}±{rec['cv'][key]['std']:.4f}  "
        f"train {rec['train'][key]:.4f}  test {rec['test'][key]:.4f}  fit {rec['fit_seconds']:.1f}s  "
        f"{rec['file_mb']:.3f}MB  1row {rec['predict_1row_ms_mean']:.2f}ms")
    return rec


def dataset_stats(X, names, y, groups, tr, te, is_clf):
    lab = {"train_mean": float(y[tr].mean()), "test_mean": float(y[te].mean()),
           "train_std": float(y[tr].std()), "test_std": float(y[te].std())}
    if is_clf:
        lab["positive_rate_train"], lab["positive_rate_test"] = lab.pop("train_mean"), lab.pop("test_mean")
    # 데이터 동일성 확인용 지문(같은 seed·크기면 같은 값)
    h = hashlib.sha256(np.ascontiguousarray(np.nan_to_num(X, nan=-9e9)).tobytes())
    h.update(y.tobytes())
    h.update(groups.astype(np.int64).tobytes())
    return {"rows_total": len(y), "rows_train": int(tr.sum()), "rows_test": int(te.sum()),
            "n_features": len(names), "features": list(names),
            "missing_rate": {n: float(np.mean(np.isnan(X[:, i]))) for i, n in enumerate(names)},
            "label": lab, "sha256_X_y_groups": h.hexdigest()}


def env_info():
    cpu = platform.processor()
    if platform.system() == "Windows":
        try:
            cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip() or cpu
        except Exception:
            pass
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "joblib": joblib.__version__, "os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--households", type=int, default=32)
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", help="결과 폴더 (기본 runs/compare/h{가구}_d{일})")
    ap.add_argument("--agents", default="cleaning,noise,temperature,lighting")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "runs" / "compare" / f"h{args.households}_d{args.days}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    logf = (out / "log.txt").open("w", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    rng = np.random.default_rng(0)
    t_all = time.perf_counter()
    split = int(args.households * 0.75)
    run = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "args": {k: v for k, v in vars(args).items() if k != "out"}, "env": env_info(),
           "protocol": {"split": f"household-level: households 0..{split - 1} train, "
                                 f"{split}..{args.households - 1} test",
                        "cv": f"GroupKFold({N_FOLDS}) over training households only; test households are "
                              "used for reporting only",
                        "preprocessing_common": "SimpleImputer(median, add_indicator=True) + StandardScaler",
                        "elimination": "none: every candidate is trained and measured with no size/latency limits",
                        "primary_metric": {"regression": "MAE", "classification": "log loss"},
                        "latency": f"single thread; model_only = final estimator on preprocessed test rows, "
                                   f"{LATENCY_CALLS} single-row calls + one 1000-row batch; pipeline = including "
                                   "preprocessing, 100 single-row calls",
                        "file_size": "joblib.dump(compress=3), same as dataset/train.py"},
           "agents": {}}
    log(f"start {args.households} households x {args.days} days, seed {args.seed} -> {out}")
    t = time.perf_counter()
    data = simulate(args.households, args.days, args.seed)
    run["simulate_seconds"] = time.perf_counter() - t
    log(f"simulate {run['simulate_seconds']:.1f}s: " + ", ".join(f"{k} {len(v)}" for k, v in data.items()))

    for agent in args.agents.split(","):
        names, is_clf, rule, chosen, _ = T.SPECS[agent]
        rows = data[agent]
        X = F.to_matrix([r for _, r, _ in rows], names)
        y = np.array([lab for _, _, lab in rows], dtype=float)
        groups = np.array([hid for hid, _, _ in rows])
        tr, te = groups < split, groups >= split
        key = "log_loss" if is_clf else "mae"
        info = {"task": "classification" if is_clf else "regression", "primary_metric": key,
                "chosen": chosen, "stats": dataset_stats(X, names, y, groups, tr, te, is_clf)}
        log(f"== {agent} ({info['task']}) train {tr.sum()} / test {te.sum()}")
        md = out / "models" / agent
        md.mkdir(exist_ok=True)
        # 규칙 baseline (학습 없음, 교차검증 없음)
        rule_tr = [rule(r) for (_, r, _), m in zip(rows, tr) if m]
        rows_te = [r for (_, r, _), m in zip(rows, te) if m]
        t = time.perf_counter()
        rule_te = [rule(r) for r in rows_te]
        rule_us = (time.perf_counter() - t) * 1e6 / max(1, len(rows_te))
        rec = {"candidate": "rule_baseline", "kind": "baseline", "train": metrics(y[tr], rule_tr, is_clf),
               "test": metrics(y[te], rule_te, is_clf), "fit_seconds": 0.0, "file_mb": 0.0,
               "predict_1row_ms_mean": rule_us / 1000, "predict_batch_us_per_row": rule_us}
        rec["gap_test_minus_train_" + key] = rec["test"][key] - rec["train"][key]
        log(f"  {'rule_baseline':24s} train {rec['train'][key]:.4f}  test {rec['test'][key]:.4f}")
        recs = [rec]
        groups_list = [("candidate", candidates(is_clf)), ("previous_v0.1", previous_v01(agent))]
        if is_clf:
            groups_list.append(("reference_clf_only", clf_only_reference()))
        for kind, cands in groups_list:
            for name, make in cands.items():
                try:
                    recs.append(run_candidate(name, make, X, y, groups, tr, te, is_clf, md, rng, log, kind))
                except Exception as e:  # 실패도 기록
                    log(f"  {name} FAILED: {e!r}")
                    recs.append({"candidate": name, "kind": kind, "error": repr(e)})
        info["results"] = recs
        run["agents"][agent] = info
        log(f"  -> {agent} done: {len(recs)} records")
        (out / "results.json").write_text(json.dumps(run, indent=1), encoding="utf-8")

    run["total_seconds"] = time.perf_counter() - t_all
    run["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "results.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    write_csv(run, out / "results.csv")
    write_tables(run, out / "tables.md")
    log(f"done in {run['total_seconds'] / 60:.1f} min -> {out}")


METRIC_NAMES = ["mae", "rmse", "r2", "log_loss", "auc", "accuracy", "brier"]


def write_csv(run, path):
    cols = (["agent", "task", "candidate", "kind", "chosen", "primary_metric", "cv_mean", "cv_std", "cv_folds",
             "cv_fit_seconds_mean", "fit_seconds", "file_mb", "predict_1row_ms_mean", "predict_1row_ms_median",
             "predict_1row_ms_p95", "predict_batch_us_per_row", "pipeline_1row_ms_mean", "pipeline_1row_ms_median"]
            + [f"{part}_{m}" for part in ("cv", "train", "test") for m in METRIC_NAMES]
            + [f"gap_test_minus_train_{m}" for m in METRIC_NAMES] + ["error"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for agent, info in run["agents"].items():
            key = info["primary_metric"]
            for r in info["results"]:
                cv = r.get("cv", {})
                tr, te = r.get("train", {}), r.get("test", {})
                w.writerow([agent, info["task"], r["candidate"], r["kind"], int(r["candidate"] == info["chosen"]), key,
                            cv.get(key, {}).get("mean", ""), cv.get(key, {}).get("std", ""),
                            ";".join(f"{v:.6f}" for v in cv.get(key, {}).get("folds", [])),
                            r.get("cv_fit_seconds_mean", ""), r.get("fit_seconds", ""), r.get("file_mb", ""),
                            r.get("predict_1row_ms_mean", ""), r.get("predict_1row_ms_median", ""),
                            r.get("predict_1row_ms_p95", ""), r.get("predict_batch_us_per_row", ""),
                            r.get("pipeline_1row_ms_mean", ""), r.get("pipeline_1row_ms_median", "")]
                           + [cv.get(m, {}).get("mean", "") for m in METRIC_NAMES]
                           + [d.get(m, "") for d in (tr, te) for m in METRIC_NAMES]
                           + [(te[m] - tr[m]) if m in te and m in tr else "" for m in METRIC_NAMES]
                           + [r.get("error", "")])


def _f(x, d=4):
    return "" if x is None or x == "" else f"{x:.{d}f}"


def write_tables(run, path):
    """results.json → 에이전트별 마크다운 표(측정값만, 영어)."""
    e, a = run["env"], run["args"]
    out = [f"# Candidate comparison — {a['households']} households × {a['days']} days (seed {a['seed']})", "",
           f"- Run: {run['started_utc']} → {run['finished_utc']} UTC ({run['total_seconds'] / 60:.1f} min; "
           f"simulation {run['simulate_seconds']:.1f} s)",
           f"- Split: {run['protocol']['split']}. Validation: {run['protocol']['cv']}.",
           f"- Environment: Python {e['python']}, scikit-learn {e['scikit-learn']}, numpy {e['numpy']}, "
           f"joblib {e['joblib']}, {e['cpu']} ({e['logical_cpus']} logical CPUs), {e['os']}",
           "- Latency is single-threaded. '1-row ms' = final estimator only (preprocessing excluded); "
           "'pipeline 1-row ms' = including preprocessing. Timings vary run to run; compare orders of magnitude.",
           "- ✅ = model shipped in `models/` (see `docs/model-selection.md`).", ""]
    for agent, info in run["agents"].items():
        key, clf, st = info["primary_metric"], info["task"] == "classification", info["stats"]
        extra = ["auc", "accuracy", "brier"] if clf else ["rmse", "r2"]
        miss = [f"{k} {v:.1%}" for k, v in st["missing_rate"].items() if v > 0]
        out += [f"## {agent} ({info['task']})", "",
                f"- Rows: {st['rows_total']:,} total / {st['rows_train']:,} train / {st['rows_test']:,} test; "
                f"{st['n_features']} features: {', '.join(st['features'])}",
                "- Missing values: " + (", ".join(miss) if miss else "none"),
                "- Label: " + ", ".join(f"{k} {v:.4f}" for k, v in st["label"].items()),
                f"- Data fingerprint (SHA-256): `{st['sha256_X_y_groups'][:16]}…`",
                f"- Primary metric: **{key}** (lower is better). Secondary: {', '.join(extra)}"
                + (" (accuracy at p ≥ 0.5)" if clf else ""), "",
                f"| Candidate | Kind | CV {key} mean ± std | Train {key} | Test {key} | Gap (test − train) | "
                + " | ".join(f"Train / test {x}" for x in extra)
                + " | Fit (s) | File (MB) | 1-row ms mean | 1-row ms median | 1-row ms p95 | Batch µs/row "
                  "| Pipeline 1-row ms |",
                "|---|---|---|---|---|---|" + "---|" * len(extra) + "---|---|---|---|---|---|---|"]
        ok = []
        for r in info["results"]:
            name = r["candidate"] + (" ✅" if r["candidate"] == info["chosen"] else "")
            if "error" in r:
                out.append(f"| {name} | {r['kind']} | error: {r['error']} |")
                continue
            ok.append(r)
            cv = r.get("cv", {}).get(key)
            out.append(" | ".join(
                [f"| {name}", r["kind"], f"{cv['mean']:.4f} ± {cv['std']:.4f}" if cv else "—",
                 _f(r["train"][key]), _f(r["test"][key]), _f(r.get(f"gap_test_minus_train_{key}"))]
                + [f"{_f(r['train'].get(x))} / {_f(r['test'].get(x))}" for x in extra]
                + [_f(r.get("fit_seconds"), 2), _f(r.get("file_mb"), 3), _f(r.get("predict_1row_ms_mean"), 3),
                   _f(r.get("predict_1row_ms_median"), 3), _f(r.get("predict_1row_ms_p95"), 3),
                   _f(r.get("predict_batch_us_per_row"), 2), _f(r.get("pipeline_1row_ms_mean"), 2)]) + " |")
        models = [r for r in ok if r["kind"] != "baseline"]
        out += ["", "Orderings (for reference):",
                "- By CV score: " + " < ".join(f"{r['candidate']} ({r['cv'][key]['mean']:.4f})" for r in
                                               sorted(models, key=lambda r: r["cv"][key]["mean"])),
                "- By test score: " + " < ".join(f"{r['candidate']} ({r['test'][key]:.4f})" for r in
                                                 sorted(models, key=lambda r: r["test"][key])),
                "- By file size: " + " < ".join(f"{r['candidate']} ({r['file_mb']:.3f} MB)" for r in
                                                sorted(models, key=lambda r: r["file_mb"])), ""]
    path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
