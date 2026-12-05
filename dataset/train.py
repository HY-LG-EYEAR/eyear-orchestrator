"""시뮬레이터 데이터로 에이전트 모델 4개(채택 모델)를 학습하고 규칙 baseline과 비교해 기록한다.

    python -m dataset.train                 # 기본: 32가구 × 28일
    python -m dataset.train --households 16 --days 14 --save   # data/에 전체 표 저장(git 제외)

결과
- models/{cleaning,noise,temperature,lighting}.joblib  (채택 모델)
- models/model_card.json                               (채택 모델의 검증·학습·테스트 지표, 학습 시간, 크기, 예측 시간)
- dataset/samples/*.jsonl                               (표마다 앞 200행, 형식 확인용)
분할: 가구 단위(앞 75% 학습, 뒤 25% 테스트) — 같은 가구가 학습·테스트에 섞이지 않는다.
검증: 학습 가구 안에서 가구 단위 4겹 교차검증(GroupKFold). 테스트 가구는 성능 보고에만 쓴다.
모델 선택 근거(후보 9종 비교)는 docs/model-selection.md, 재현은 python -m dataset.compare.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import (brier_score_loss, log_loss, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from dataset.simulate import simulate
from orchestrator import agents as A
from orchestrator import features as F

ROOT = Path(__file__).resolve().parent.parent
VERSION = "0.2"
N_FOLDS = 4


def prep():
    """공통 전처리: 결측은 학습 데이터 중앙값으로 채우고 결측 여부 열을 덧붙임 → 표준화."""
    return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]


SPECS = {
    # agent: (특징 이름, 분류?, 규칙 baseline, 채택 모델 이름, 생성 함수) — docs/model-selection.md에서 고른 모델
    "cleaning": (F.CLEAN_FEATURES, False, A.rule_clean, "poly2_linear",
                 lambda: make_pipeline(*prep(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                       Ridge(alpha=1.0))),
    "noise": (F.NOISE_FEATURES, True, A.rule_noise, "mlp",
              lambda: make_pipeline(*prep(), MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                           max_iter=200, random_state=0))),
    "temperature": (F.TEMP_FEATURES, False, A.rule_vote, "linear_elasticnet",
                    lambda: make_pipeline(*prep(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000))),
    "lighting": (F.LIGHT_FEATURES, True, A.rule_sleep, "hist_gradient_boosting",
                 lambda: make_pipeline(*prep(), HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                                               random_state=0))),
}


def metrics(y, pred, is_clf: bool, digits: int | None = 4) -> dict:
    pred = np.asarray(pred, dtype=float)
    if is_clf:
        p = np.clip(pred, 1e-6, 1 - 1e-6)
        out = {"log_loss": log_loss(y, p, labels=[0, 1]), "auc": roc_auc_score(y, p),
               "accuracy": np.mean((p >= 0.5) == (y == 1)), "brier": brier_score_loss(y, p)}
    else:
        out = {"mae": mean_absolute_error(y, pred), "rmse": np.sqrt(mean_squared_error(y, pred)),
               "r2": r2_score(y, pred)}
    return {k: float(v) if digits is None else round(float(v), digits) for k, v in out.items()}


def predict(model, X, is_clf):
    return model.predict_proba(X)[:, 1] if is_clf else model.predict(X)


def one_row_ms(model, X, is_clf, calls: int = 200) -> float:
    """서비스처럼 1행씩 예측할 때 평균 시간(ms, 전처리 포함)."""
    idx = np.random.default_rng(0).integers(0, len(X), calls)
    t = time.perf_counter()
    for i in idx:
        predict(model, X[i:i + 1], is_clf)
    return round((time.perf_counter() - t) * 1000 / calls, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--households", type=int, default=32)
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save", action="store_true", help="전체 표를 data/에 jsonl로 저장")
    args = ap.parse_args()

    t0 = time.time()
    data = simulate(args.households, args.days, args.seed)
    print(f"시뮬레이션 {time.time() - t0:.0f}초: " + ", ".join(f"{k} {len(v)}행" for k, v in data.items()))
    split = int(args.households * 0.75)

    samples = ROOT / "dataset" / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    import platform

    import sklearn

    card = {"version": VERSION, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "env": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__, "joblib": joblib.__version__},
            "data": {"households": args.households, "days": args.days, "seed": args.seed,
                     "split": f"households 0..{split - 1} train, {split}..{args.households - 1} test",
                     "validation": f"GroupKFold({N_FOLDS}) by household within the training households"},
            "selection": "docs/model-selection.md",
            "agents": {}}

    for agent, (names, is_clf, rule, kind, make) in SPECS.items():
        rows = data[agent]
        with (samples / f"{agent}.jsonl").open("w", encoding="utf-8") as f:
            for hid, row, y in rows[:200]:
                f.write(json.dumps({"household": hid, **{k: (None if isinstance(v, float) and math.isnan(v) else v)
                                                         for k, v in row.items()}, "label": y}) + "\n")
        if args.save:
            (ROOT / "data").mkdir(exist_ok=True)
            with (ROOT / "data" / f"{agent}.jsonl").open("w", encoding="utf-8") as f:
                for hid, row, y in rows:
                    f.write(json.dumps({"household": hid, **row, "label": y}, default=str) + "\n")

        X = F.to_matrix([r for _, r, _ in rows], names)
        y = np.array([lab for _, _, lab in rows], dtype=float)
        groups = np.array([hid for hid, _, _ in rows])
        tr = groups < split
        key = "log_loss" if is_clf else "mae"

        # 검증: 학습 가구만으로 가구 단위 교차검증
        folds = []
        for a, b in GroupKFold(n_splits=N_FOLDS).split(X[tr], y[tr], groups[tr]):
            m = make().fit(X[tr][a], y[tr][a])
            folds.append(metrics(y[tr][b], predict(m, X[tr][b], is_clf), is_clf, digits=None)[key])

        t = time.perf_counter()
        model = make().fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t
        path = ROOT / "models" / f"{agent}.joblib"
        joblib.dump({"model": model, "kind": kind, "version": VERSION, "features": names}, path, compress=3)

        card["agents"][agent] = {
            "model": kind, "task": "classification" if is_clf else "regression", "primary_metric": key,
            "rows_train": int(tr.sum()), "rows_test": int((~tr).sum()),
            "rule_test": metrics(y[~tr], [rule(r) for (_, r, _), m in zip(rows, ~tr) if m], is_clf),
            "cv": {"mean": round(float(np.mean(folds)), 4), "std": round(float(np.std(folds)), 4),
                   "folds": [round(float(v), 4) for v in folds]},
            "train": metrics(y[tr], predict(model, X[tr], is_clf), is_clf),
            "test": metrics(y[~tr], predict(model, X[~tr], is_clf), is_clf),
            "fit_seconds": round(fit_s, 2), "file_kb": round(path.stat().st_size / 1024, 1),
            "predict_1row_ms": one_row_ms(model, X[~tr], is_clf),
        }
        c = card["agents"][agent]
        print(f"{agent:12s} {kind:24s} 검증 {key} {c['cv']['mean']}±{c['cv']['std']}  학습 {c['train'][key]}  "
              f"테스트 {c['test'][key]}  규칙 {c['rule_test'][key]}  {c['file_kb']}KB  {c['predict_1row_ms']}ms")

    (ROOT / "models" / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료 {time.time() - t0:.0f}초 → models/")


if __name__ == "__main__":
    main()
