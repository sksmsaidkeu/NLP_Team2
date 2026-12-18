"""DINOv2 영상 검색 + bge-reranker-v2-m3 LoRA 재정렬을 한 번에 돌린다 (팀 보고서의 'DINOv2 + bge LoRA' 구성, 영상 쌍 6-fold).
순서: ① DINOv2 프레임 임베딩(data/frame_embeddings_dinov2.npz가 없으면 data/frames의 프레임 이미지로 계산)
      ② fold마다 재정렬기 LoRA 학습 (finetune_reranker_pair.py, CUDA GPU 필요)
      ③ 검색 평가: 학습 전(ep0) / 학습 후(ep<에폭>) Hit@k·MRR (API 없음)
      ④ --with-qa: QA 평가 (Claude 호출, ANTHROPIC_API_KEY 필요. 저장된 호출 기록이 있으면 새로 부르지 않음)
실행: python eval/run_dinov2_bge_lora.py [--lr 1e-4] [--epochs 4] [--recompute-embeddings] [--skip-train] [--with-qa]
어댑터는 ~/reranker_adapters(환경변수 RERANKER_ADAPTER_DIR)에 저장된다. 각 단계는 따로 실행할 수도 있다(README 부록 참고).
"""
import argparse
import os
import subprocess
import sys

import pandas as pd  # noqa: F401  torch보다 먼저 (Windows 비정상 종료 회피)

from data_loading import DEFAULT_EMBEDDINGS, embeddings_path
from finetune_reranker_pair import adapter_label

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))


def run(script, *args):
    command = [sys.executable, os.path.join(EVAL_DIR, script), *map(str, args)]
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description="DINOv2 + bge-reranker LoRA 파이프라인 (임베딩 → 학습 → 평가)")
    parser.add_argument("--lr", type=float, default=1e-4, help="LoRA 학습률 (보고서 값 1e-4)")
    parser.add_argument("--epochs", type=int, default=4, help="에폭 (보고서 값 4)")
    parser.add_argument("--recompute-embeddings", action="store_true", help="DINOv2 임베딩 파일이 있어도 프레임 이미지로 다시 계산")
    parser.add_argument("--skip-train", action="store_true", help="LoRA 학습을 건너뛰고 이미 저장된 어댑터로 평가만")
    parser.add_argument("--with-qa", action="store_true", help="QA 평가까지 (Claude API 필요)")
    args = parser.parse_args()
    reranker = f"bge-ft-lr{adapter_label(args.lr, 0, 1.0)}-ep{args.epochs}"
    baseline = f"bge-ft-lr{adapter_label(args.lr, 0, 1.0)}-ep0"

    if args.recompute_embeddings or not os.path.exists(embeddings_path(DEFAULT_EMBEDDINGS)):
        run("make_frame_embeddings.py", "--model", "dinov2", "--name", DEFAULT_EMBEDDINGS)
    else:
        print(f"기존 DINOv2 임베딩 사용: {embeddings_path(DEFAULT_EMBEDDINGS)}")
    if not args.skip_train:
        run("finetune_reranker_pair.py", "--lr", args.lr, "--epochs", args.epochs)
    for name in (baseline, reranker):
        run("evaluate_retrieval_qapair_reranker_kfold.py", "--reranker", name)
    if args.with_qa:
        for name in (baseline, reranker):
            run("evaluate_qa_pair_kfold.py", "--reranker", name)


if __name__ == "__main__":
    main()
