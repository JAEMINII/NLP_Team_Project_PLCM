"""Build the full-data notebook before execution; stages themselves are resumable."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "세용_Y1_Y2_Y3_전체10000기사.ipynb"


def md(value):
    return nbf.v4.new_markdown_cell(textwrap.dedent(value).strip())


def code(value):
    return nbf.v4.new_code_cell(textwrap.dedent(value).strip())


def main():
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {"kernelspec": {"name": "plcm-full", "display_name": "PLCM full (Python)", "language": "python"}}
    notebook.cells = [
        md("""# 세용 Y1·Y2·Y3 — 전체 10,000기사
        원본 source_id 분할 7,000/1,500/1,500을 유지한다. 모든 품질 상태를 보존하고,
        줄 과제에서만 unchanged AI 줄을 제외한다. 사전에 고정한 설정은 protocol.json에 있다.
        기사 본문만 입력하며 모델·품질·마스크 메타데이터는 피처로 사용하지 않는다.
        공통 Okt 줄 토큰을 연결해 문서 토큰을 만들고, 학습은 train, 설정 선택은 validation으로 한다.
        모든 단계는 파일 해시를 확인해 중간 저장 결과에서 재개할 수 있다."""),
        code("""
            from pathlib import Path
            import os, sys
            import pandas as pd
            from IPython.display import Image, display
            ROOT = Path.cwd()
            if not (ROOT / 'src' / 'data_runtime.py').exists():
                ROOT = ROOT / 'plcm_v8_full'
            sys.path.insert(0, str(ROOT / 'src'))
            from data_runtime import prepare_data
            from pipeline import stage_y1, stage_y2, stage_y3, stage_oof, progress
            print('프로젝트', ROOT.resolve())
            print('PYTHONHASHSEED', os.environ.get('PYTHONHASHSEED'))
        """),
        md("""## 원본 전체 검증과 공통 토큰화
        source_id/원본 분할/모든 본문·정답 길이/AI 줄 수/0-based 동일 AI 줄 번호를 검증한다.
        Okt norm=False, stem=False, 모든 품사 사용, 불용어·문장부호 제거 없음.
        SQLite에 완료한 기사부터 저장하며 Java·분석기 버전 또는 본문이 바뀌면 새로 계산한다."""),
        code("""
            progress('DATA', 'running')
            state = prepare_data()
            progress('DATA', 'complete', {'documents': len(state['documents']), 'eligible_lines': state['run_config']['n_lines_eligible']})
            display(pd.crosstab(state['documents']['split'], state['documents']['variant_type']))
            display(state['documents']['quality_status'].value_counts().rename('기사 수'))
            print('전체 줄', state['run_config']['n_lines_total'], '제외', state['run_config']['n_lines_excluded'], '유효', state['run_config']['n_lines_eligible'])
        """),
        md("""## Y1. Human-only bigram Perplexity
        human train 1,400기사만으로 사전과 add-1 bigram LM을 학습한다.
        낮은 PPL=AI의 방향을 사전에 고정하고 문서·줄 임계값은 validation Macro-F1로 고른다.
        raw PPL/NLL/OOV와 판별 점수를 보관하며, test에서 방향이나 임계값을 다시 고르지 않는다."""),
        code("""
            y1 = stage_y1(state)
            display(pd.DataFrame(y1['validation']))
            display(pd.DataFrame(y1['test']))
            display(pd.DataFrame(y1['by_variant']))
            display(Image(filename=str(ROOT / 'results' / 'y1_ppl_distributions.png')))
        """),
        md("""## Y2. FastText · PV-DBOW · TF-IDF+LSA와 cosine KNN
        train에서만 세 표현을 학습하고 모두 L2 정규화한다. 차원은 각 100이다.
        k=1/3/5/7/9/11/15/21/31 중 validation Macro-F1, AUROC, 작은 k 순으로 선택한다.
        최종 표현도 validation으로 고른 뒤 고정하고 test를 보고한다.
        FastText OOV subword를 유지하며, 시드와 단일 worker를 고정한다."""),
        code("""
            y2 = stage_y2(state)
            display(pd.DataFrame(y2['comparison']))
            display(pd.DataFrame(y2['test']))
            print('validation 선택 표현', y2['best_representation'])
        """),
        md("""## Y3. 균형 test t-SNE
        validation에서 고른 표현으로 test 각 유형 150기사씩 750개를 그린다.
        perplexity=30, cosine 거리, init=pca를 사전 고정했다. 유형 색은 표시용이다.
        trustworthiness는 이웃 보존 정도이며 분류 성능이나 표현 선택 기준이 아니다."""),
        code("""
            y3 = stage_y3(state, y2)
            display(Image(filename=str(ROOT / 'results' / 'y3_tsne.png')))
            print('trustworthiness', y3['trustworthiness'])
        """),
        md("""## 이후 결합용 train OOF 점수
        원래 train에서 source_id를 변형별 층화 5-fold로 나눠 각 fold 안에서 LM·표현·KNN을 재학습한다.
        validation으로 이미 고른 표현·k를 사용하며 여기서 다시 모델을 선택하지 않는다.
        이후 결합용 CSV는 train을 OOF로 교체하고 validation/test의 기존 held-out 점수를 유지한다.
        PPL은 보정된 확률이 아니므로 다른 점수와 결합하기 전 validation 기준 보정이 필요하다."""),
        code("""
            oof = stage_oof(state, y2)
            print('OOF 완료', oof['n_train_articles'], '기사,', oof['n_folds'], 'fold')
            display(pd.DataFrame([{'fold': f['fold'], '학습 기사': f['n_fit_articles'],
                '평가 기사': f['n_holdout_articles'], 'human LM 기사': f['n_lm_human_articles']}
                for f in oof['folds']]))
        """),
        md("""## 결과표·보고서 저장
        공통 점수 열은 source_id,variant_type,line_idx,score,split이다.
        문서 line_idx=-1, 줄 0-based이며 동일 AI 줄은 공유 점수에서 제외한다.
        전체에는 review_needed 3,018기사가 포함돼 원본 품질에 조건부인 결과다.
        기존 pilot test 15기사도 원래 분할대로 포함된다. 성민 결합·BERT 비교는 공동 후속 과제다."""),
        code("""
            from reporting import write_summary
            summary = write_summary(state, y1, y2, y3, oof)
            display(pd.DataFrame(summary['comparison']))
            display(pd.DataFrame(summary['test_table']))
            progress('ANALYSIS', 'complete', {'summary': 'results/summary.json'})
            print('저장 완료', ROOT / 'results' / 'summary.json')
        """),
    ]
    nbf.validate(notebook)
    nbf.write(notebook, DESTINATION)
    print(DESTINATION)


if __name__ == '__main__':
    main()
