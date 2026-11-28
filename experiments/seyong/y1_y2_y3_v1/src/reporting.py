"""Generate shared tables and the Korean report from completed, fixed results."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from common import ROOT, RESULTS, SEED, write_csv, write_json


def write_summary(state, y1, y2, y3, oof):
    comparison = []
    for value in y1["validation"]:
        comparison.append({"실험ID": value["experiment_id"],
            "바꾼 것": "문서 PPL" if value["unit"] == "document" else "줄 PPL",
            "설정": f"human train {y1['human_train_articles']}; bigram add-1; validation threshold",
            "val Macro-F1": value["macro_f1"], "val AUROC": value["auroc"],
            "비고": f"threshold={value['threshold']:.8f}; score=-mean_NLL"})
    for value in y2["comparison"]:
        comparison.append({"실험ID": "Y2", "바꾼 것": value["representation"],
            "설정": f"cosine KNN, uniform, k={value['k']}, dimensions={value['dimension']}",
            "val Macro-F1": value["val_macro_f1"], "val AUROC": value["val_auroc"],
            "비고": "validation selected" if value["representation"] == y2["best_representation"] else ""})
    write_csv(RESULTS / "experiment_comparison.csv", comparison)
    tests = [*y1["test"], *y2["test"]]
    for row in tests:
        row.setdefault("unit", "document")
    write_csv(RESULTS / "final_test_comparison.csv", tests)
    docs = state["documents"]
    quality = docs["quality_status"].value_counts().to_dict()
    summary = {"protocol_id": "seyong_y_full_v1_20261119", "seed": SEED,
               "run_config": state["run_config"], "dataset_report": state["dataset_report"],
               "quality_status_counts": quality,
               "y1": y1, "y2": y2, "y3": y3, "oof": oof,
               "comparison": comparison, "test_table": tests,
               "majority_document_baseline": {"prediction": 1, "macro_f1": 4/9, "auroc": .5},
               "limitations": [
                   f"All {quality.get('review_needed', 0)} supplied review_needed articles retained; results are conditional on this delivered dataset.",
                   "Quality status/model/assignee/mask metadata are not predictive features.",
                   "Original source_id splits retained; pilot documents remain included, including 15 previously evaluated pilot test articles.",
                   "Ordinary train scores are in-sample/not fully OOF; use the separate OOF-fusion score exports for later fusion.",
                   "OOF train and held-out validation/test use different fitted models; negative mean NLL is not a calibrated AI probability.",
                   "PPL direction fixed in advance; thresholds and KNN choices use validation, never test.",
                   "t-SNE/trustworthiness measure visualization/neighborhood preservation, not classification performance.",
                   "No fusion with Seongmin or BERT model is trained in this Y1/Y2/Y3 run."]}
    write_json(RESULTS / "summary.json", summary)
    write_report(state, summary)
    return summary


def _md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                       *["| " + " | ".join(str(value) for value in row) + " |" for row in rows]])


def _fmt(value):
    return "—" if value is None else f"{float(value):.4f}"


def write_report(state, summary):
    y1, y2, y3 = summary["y1"], summary["y2"], summary["y3"]
    config = state["run_config"]
    quality = summary["quality_status_counts"]
    val_table = _md_table(["실험", "설정", "val Macro-F1", "val AUROC"],
        [[row["바꾼 것"], row["설정"], _fmt(row["val Macro-F1"]), _fmt(row["val AUROC"])]
         for row in summary["comparison"]])
    test_table = _md_table(["실험", "test 수", "Macro-F1", "AUROC", "AI 양성 F1"],
        [[row.get("representation", row["experiment_id"]), row["n"], _fmt(row["macro_f1"]),
          _fmt(row["auroc"]), _fmt(row["ai_f1"])] for row in summary["test_table"]])
    split_table = pd.crosstab(state["documents"]["split"], state["documents"]["variant_type"])
    split_table = split_table.reindex(index=["train", "validation", "test"],
                                    columns=["human", "full", "front", "middle", "end"])
    data_table = _md_table(["분할", "기사", "human", "full", "front", "middle", "end"],
        [[split, int(split_table.loc[split].sum()), *map(int, split_table.loc[split])]
         for split in split_table.index])
    line_table = _md_table(["유형", "유효 줄", "AI F1", "AI recall", "human 오탐률", "AUROC"],
        [[row["variant_type"], row["n"], _fmt(row["ai_f1"]), _fmt(row["ai_recall"]),
          _fmt(row["false_positive_rate"]), _fmt(row["auroc"])] for row in y1["by_variant"]])
    best = y2["best_representation"]
    best_test = next(row for row in y2["test"] if row["representation"] == best)
    doc_test = next(row for row in y1["test"] if row["unit"] == "document")
    line_test = next(row for row in y1["test"] if row["unit"] == "line")
    ppl_interpretation = (
        "문서·줄 PPL의 AUROC가 모두 0.5 미만이어서 ‘낮은 PPL이 AI 글의 단서’라는 방향의 분리성을 확인하지 못했다."
        if doc_test["auroc"] < .5 and line_test["auroc"] < .5 else
        "PPL의 고정 가설 방향은 문서·줄 AUROC와 사람 기사 오탐률을 함께 보고 해석한다.")
    text = f"""# 세용 Y1·Y2·Y3 — 전체 10,000기사 실행 결과

제공받은 `DATASET-20261119T054025Z-1-001.zip`의 원본 전체를 사용했다. 분석 담당자 세용의 Y1(PPL), Y2(의미 표현+KNN), Y3(t-SNE)를 실행했으며, 데이터와 코드·결과는 이 폴더에 저장했다. 원본 기사나 품질 상태를 임의 수정하지 않았다.

## 데이터와 공통 규칙

{data_table}

전체 {config['n_lines_total']:,}줄 중 0-based `unchanged_ai_line_indices`에 해당하는 동일 AI 줄 {config['n_lines_excluded']:,}줄을 줄 선택·평가·공유 점수에서 제외했다. 유효 줄은 {config['n_lines_eligible']:,}개다. 제외 후에도 줄 번호를 다시 매기지 않았다. 문서 분류의 AI 개입 정답은 그대로 유지했다.

품질 상태는 human {quality.get('human',0):,}, pass {quality.get('pass',0):,}, review_needed {quality.get('review_needed',0):,}기사다. 이는 제공된 전체 데이터에 대한 실험이며 검토대기 기사를 승인 완료로 바꾸지 않았다. `data/dataset_report.json`에 QC 플래그·변형·생성 담당자·모델별 분포와 원본 해시를 기록했다.

Okt의 norm=False, stem=False, 모든 품사를 사용하며 불용어·문장부호를 제거하지 않는다. 추가 참고 코드와 같이 줄별 토큰을 한 번 구해 공유하고, 문서 토큰은 해당 줄 토큰을 순서대로 연결했다. 본문만 입력하고 생성 모델·담당자·품질·마스크 위치는 모델 피처로 쓰지 않았다. seed={SEED}, 단일 worker를 사용했다.

사전·언어모델·임베딩·TF-IDF·LSA는 train에서만 학습했다. PPL 방향은 사전에 낮은 PPL=AI로 고정하고, 임계값·KNN k·최고 표현은 validation으로 정했다. test는 선택을 고정한 뒤 보고용으로 계산했다. 참고 코드의 train 전체 표현을 사전학습한 상태에서 CV 점수를 고르는 방식은 사용하지 않았다.

## Validation 선택 결과

{val_table}

최고 Y2 표현은 **{best}**, k={best_test['k']}다. 선택 기준은 Macro-F1, AUROC, 작은 k 순이고 표현까지 동점이면 fasttext_mean/doc2vec_dbow/tfidf_lsa 순이다. 전체 설정은 실행 전에 작성한 `protocol.json`과 실제 `results/y2_settings.json`에서 확인할 수 있다.

## 고정 설정의 Test 결과

{test_table}

문서 PPL의 Macro-F1은 {_fmt(doc_test['macro_f1'])}, AUROC는 {_fmt(doc_test['auroc'])}다. 선택된 KNN의 Macro-F1은 {_fmt(best_test['macro_f1'])}, AUROC는 {_fmt(best_test['auroc'])}다. 항상 AI로 판정하는 문서 기준선은 Macro-F1=0.4444, AUROC=0.5이므로 이 기준과 함께 해석해야 한다. test를 본 뒤 방향·임계값·표현을 바꾸지 않았다.

사람 기사 300개 중 PPL은 {doc_test['tn']}개를 사람으로 맞히고 {doc_test['fp']}개를 AI로 오탐했다(오탐률 {_fmt(doc_test['false_positive_rate'])}). 선택된 KNN은 {best_test['tn']}개를 사람으로 맞히고 {best_test['fp']}개를 AI로 오탐했다(오탐률 {_fmt(best_test['false_positive_rate'])}). AI가 80%인 데이터이므로 높은 AI 양성 F1·정확도만으로 탐지력이 충분하다고 판단하면 안 된다. PPL의 고정 가설 방향은 문서·줄 AUROC 및 분포의 겹침으로 함께 평가한다.

이번 실행에서는 {ppl_interpretation} 선택된 {best} KNN의 AUROC는 {_fmt(best_test['auroc'])}다. t-SNE의 trustworthiness는 이 결과를 대체하는 탐지 성능이 아니다. 이 수치는 해당 방법을 동일 데이터·분할에서 평가한 결과로 보관한다.

과제 B 줄 PPL의 전체 AI 양성 F1은 {_fmt(line_test['ai_f1'])}, AUROC는 {_fmt(line_test['auroc'])}다. 유형별 결과는 다음과 같다.

{line_table}

human/full처럼 한 클래스만 있는 유형은 AUROC가 정의되지 않는다. 이 경우 human은 오탐률, full은 AI recall/F1을 중심으로 읽는다. 문서 유형별 AUROC는 각 AI 유형과 human을 묶어 계산했으며 `y1_document_test_by_variant.csv`, `y2_document_test_by_variant.csv`에 AI 판정률과 함께 저장했다.

![Y1 test PPL 분포](results/y1_ppl_distributions.png)

## Y3 시각화

validation에서 고른 {best}의 test 기사 {y3['n']:,}개를 유형별 {y3['per_variant']}개씩 표시했다. cosine 거리, perplexity={y3['perplexity']}, init=pca를 사용했다. trustworthiness@{y3['trustworthiness_neighbors']}={y3['trustworthiness']:.4f}는 이웃 구조 보존 정도이며 분류 점수가 아니다.

![Y3 balanced test t-SNE](results/y3_tsne.png)

## 점수 공유와 OOF

점수 CSV의 공통 열은 `source_id, variant_type, line_idx, score, split`이다. 문서는 line_idx=-1, 줄은 0-based다. PPL score는 -mean_NLL로 확률이 아니며 KNN score는 AI 이웃 비율이다.

- 일반 `y1_*_scores.csv`와 `y2_*_scores.csv`는 전체 train 모델의 진단·평가 결과다. train PPL에는 LM이 본 human 기사가 포함되고, 일반 train KNN 점수도 자기 이웃만 제외한 값이다.
- 이후 결합용으로는 `y1_document_oof_fusion_scores.csv`, `y1_line_oof_fusion_scores.csv`, `y2_best_knn_oof_fusion_scores.csv`를 사용한다. 원래 train을 변형별 층화 5-fold로 나눠 각 문서의 전체 표현·LM·KNN 학습에서 그 문서를 제외한 train OOF 점수로 교체하고, validation/test는 원래 전체 train 모델의 점수를 유지했다.
- `oof_fold_manifest.csv`와 `oof_folds/` 메타데이터에 fold 학습·평가 ID를 보관했다. OOF 단계는 최고 표현·k를 다시 고르는 실험이 아니다. PPL의 fold별 사전과 척도가 달라 결합 전에 validation 기준 보정이 필요하다.

## Pilot·참고 코드와 달라진 점

전체 10,000기사로 확대해 LSA는 실제 100차원이다. FastText/Doc2Vec은 수업 참고 코드의 min_count=5를 사용했고, FastText 문자 subword 길이는 한국어 참고 설정 2~4, bucket은 메모리를 고려해 사전 고정한 200000이다. OOV는 subword 벡터로 포함한다. k 후보에 31을 추가했다. 소표본 결과와의 차이를 데이터 양만의 효과로 해석할 수 없다.

기존 pilot 100기사는 전체 데이터에 포함돼 있으며 원래 test 중 15기사는 pilot에서 이미 평가했다. 본 실행은 원래 공유 분할을 유지하고, 별도의 새 독립 테스트셋을 만들지 않았다. 데이터가 확정돼 바뀌면 원본 해시·전처리·모델 체크포인트를 갱신해 다시 실행해야 한다. 성민 점수와의 결합 및 BERT 비교는 이 Y1~Y3 결과를 공유한 뒤 진행할 공동 과제다.

## 저장·재실행

`세용_Y1_Y2_Y3_전체10000기사.ipynb`는 실행 출력이 저장된 노트북이다. 코드와 `requirements.txt`, `protocol.json`, 점수·표·그림·검증 결과를 함께 제공한다. 재실행은 Windows PowerShell에서 아래와 같이 한다.

```powershell
cd "{ROOT}"
python .\\src\\prepare_environment.py
.\\run_full.ps1
```

현재 PC는 검증된 기존 pilot Python·Java를 재사용했다. 다른 PC에서는 준비 스크립트가 격리된 `.venv`와 휴대용 Java를 설치한다. 실제 패키지 위치를 찾아 처리하므로 전역 설치 경로를 가정하지 않으며, Java·패키지 내용 해시가 바뀌면 토큰 캐시가 분리된다.

형태소 결과는 SQLite에 25기사마다 저장한다. 모델·벡터·실험 단계·OOF fold별 체크포인트와 파일 해시를 확인해 완료 부분을 재사용한다. `results/progress.json`은 실행 상태, `results/verification_report.json`은 산출물 검증이다. `src/verify_outputs.py`는 저장된 점수로 지표를 독립 재계산한다. 공유 ZIP에는 실행환경 바이너리와 재생성 가능한 대형 모델을 제외하며 파일 해시 목록을 포함한다.
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    (ROOT / "최종_분석결과_세용.md").write_text(text, encoding="utf-8")
