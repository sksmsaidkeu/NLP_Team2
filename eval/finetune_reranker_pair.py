"""영상 쌍 k-fold용 재정렬기 대조학습: bge-reranker-v2-m3 + LoRA를 data/pair_splits.csv의 fold마다 따로 학습한다.
누수 차단: fold f의 test 쌍에 나오는 영상(질의·지식 모두), 그 영상들과 같은 group의 영상, 설명 텍스트가 이들과 같은 영상은
  학습 질문으로도 오답으로도 쓰지 않는다. 어댑터 lrpairg<학습률>.
  --keep-group-leak: 같은 group 영상을 빼지 않던 이전 방식(어댑터 lrpair<학습률>, README 표의 결과). test 영상과 같은 group인데
  설명이 달라 학습에 남는 질의 영상이 fold1 4개·fold2 1개·fold5 1개 생긴다. 다른 fold는 두 방식의 학습 데이터가 같다.
  (test 질의 영상 대부분이 같은 fold의 train 쌍에도 질의 영상으로 나오는데, qdesc DB에서 정답 텍스트 = 질의 영상 자신의 설명이라
  train 쌍을 그대로 쓰면 test의 (질문, 정답 설명) 입력을 그대로 학습하게 된다.)
학습 질문: fold f train 쌍의 질의 영상(test 영상 제외)의 질문 4종(정답이 빈 질문 제외, evaluate_qa.questions_of).
정답: 질의 영상 자신의 설명 (평가의 덮어쓴 DB에서 같은 group 지식 영상의 설명 = 질의 영상 설명).
오답 NEGATIVES개(에폭마다 새로): 후보 = 임베딩에 있는 영상 중 질의 영상·같은 group·test 영상·설명이 정답과 같은 영상을 뺀 것.
  평가처럼 이미지 유사도(영상별 최대 코사인 유사도, 질의 영상 프레임 평균) 상위 HARD_POOL개에서 HARD개, 나머지 후보에서 무작위로 채운다.
  --same-building N(기본 0 = 위 방식 그대로): 오답 = 같은 건물(영상 경로 앞부분) 후보에서 무작위 N개 + 다른 건물 후보의 이미지 상위
  HARD_POOL개에서 SB_HARD개 + 나머지 다른 건물 무작위. 같은 건물 후보가 N개보다 적으면 모자란 만큼 다른 건물 상위 풀에서 더 뽑는다.
  (평가 상위 5개 오답의 49%가 같은 건물인데 기본 방식은 약 21%라서 만든 옵션. 어댑터 lrpairgsb<N>-<학습률>)
손실: -log_softmax(logits)[정답] (정답 1 + 오답 N 중 정답 고르기, InfoNCE). 로그에 에폭별 평균 손실과 정답 1등 비율(학습 질문 기준)을 남긴다.
어댑터: reranker.ADAPTER_DIR/lrpairg<학습률>/fold<f>/epoch<e>  → 재정렬기 이름 bge-ft-lrpairg<학습률>-ep<e>
  epoch0 = 학습 전 어댑터(LoRA B가 0이라 사전학습 모델과 같음). 같은 fp32 계산 경로의 기준선으로 쓴다.
실행: python eval/finetune_reranker_pair.py --lr 5e-4 --epochs 4 [fold ...] [--same-building 3] [--keep-group-leak] [--dry]
평가: python eval/evaluate_retrieval_qapair_reranker_kfold.py --reranker bge-ft-lrpairg0.0005-ep4
      python eval/evaluate_qa_pair_kfold.py --reranker bge-ft-lrpairg0.0005-ep4
"""
import argparse
import random
import time

import numpy as np

from data_loading import load_descriptions, load_frames
from evaluate_qa import QUESTION_TYPES, questions_of
from evaluate_retrieval_qapair_all import video_max_scores
from finetune_reranker import LORA_ALPHA, LORA_DROPOUT, LORA_RANK, MICRO_BATCH, WARMUP_FRACTION, learning_rate_label
from kfold_common import load_folds
from reranker import BASE_MODEL, FOLD_PREFIX, MAX_LENGTH, adapter_path

NEGATIVES = 7   # 정답 1 + 오답 7 = 8쌍 (실험 b와 같은 쌍 수)
HARD = 4        # 그중 이미지 유사도 상위 풀에서 뽑는 수
HARD_POOL = 10
SB_HARD = 2     # --same-building일 때 다른 건물 상위 풀에서 뽑는 수 (나머지는 다른 건물 무작위)


def building_of(video):
    return video.split("/")[0]


def fold_items(fold, group_gt, descriptions, frames, embeddings, same_building=0, keep_group_leak=False):
    """fold의 학습 질문 [(질의 영상, 질문, 정답 설명, 어려운 오답 설명 목록, 나머지 오답 설명 목록, 같은 건물 오답 설명 목록)]과
    제외한 test 영상. same_building이 0이면 같은 건물 목록은 비고 어려운/나머지는 건물 구분 없이 나눈다(기존 방식).
    0보다 크면 어려운/나머지는 다른 건물 후보만, 같은 건물 후보는 따로 담는다."""
    test_videos = set(fold.test["query"]) | set(fold.test["knowledge"])
    if not keep_group_leak:  # group 안 쌍은 모든 순서가 있어서 group_gt[영상] = 같은 group의 다른 영상 전부
        test_videos |= {video for test_video in sorted(test_videos) for video in group_gt.get(test_video, ())}
    # 설명 텍스트가 같은 영상이 있다(129개 중 고유 107): test 영상과 텍스트가 같은 영상도 질문·오답 모두에서 뺀다
    test_texts = set(descriptions.loc[sorted(test_videos), "place_description"])
    text_of = descriptions["place_description"]
    train_queries = sorted(video for video in set(group_gt) - test_videos if text_of[video] not in test_texts)
    frame_video = frames.video_id.to_numpy()
    videos = np.array(sorted(set(frame_video)))
    items = []
    for query in train_queries:
        own = text_of[query]
        blocked = test_videos | group_gt[query] | {query}
        keep = [i for i, video in enumerate(videos)
                if video not in blocked and text_of[video] != own and text_of[video] not in test_texts]
        scores = video_max_scores(embeddings[frame_video == query] @ embeddings.T, frame_video, videos).mean(axis=0)
        ranked = [videos[i] for i in sorted(keep, key=lambda i: -scores[i])]
        same = []
        if same_building:
            same = [text_of[v] for v in ranked if building_of(v) == building_of(query)]
            ranked = [v for v in ranked if building_of(v) != building_of(query)]
        hard = [text_of[v] for v in ranked[:HARD_POOL]]
        rest = [text_of[v] for v in ranked[HARD_POOL:]]
        for _, question, _ in questions_of(descriptions, query, QUESTION_TYPES):
            items.append((query, question, own, hard, rest, same))
    assert not {item[0] for item in items} & test_videos
    assert not {item[2] for item in items} & test_texts
    assert not {t for item in items for t in item[3] + item[4] + item[5]} & test_texts
    return items, test_videos


def sample_negatives(rng, hard, rest, same, same_building):
    """한 스텝의 오답 NEGATIVES개. same_building 0이면 기존과 같은 순서로 rng를 쓴다(기존 어댑터 재현)."""
    if not same_building:
        negatives = rng.sample(hard, min(HARD, len(hard)))
        return negatives + rng.sample(rest, min(NEGATIVES - len(negatives), len(rest)))
    negatives = rng.sample(same, min(same_building, len(same)))
    hard_count = SB_HARD + (same_building - len(negatives))  # 같은 건물이 모자라면 다른 건물 상위 풀에서 더
    negatives += rng.sample(hard, min(hard_count, len(hard)))
    return negatives + rng.sample(rest, min(NEGATIVES - len(negatives), len(rest)))


def adapter_label(learning_rate, same_building, keep_group_leak=False):
    """lrpairg0.0001 / lrpairgsb3-0.0001(--same-building 3)의 lr 뒤 부분. --keep-group-leak이면 g 없이 이전 이름
    (lrpair0.0001, lrpairsb3-0.0001). reranker.FINETUNED_NAME이 읽을 수 있는 형식."""
    return (FOLD_PREFIX + ("" if keep_group_leak else "g") + (f"sb{same_building}-" if same_building else "")
            + learning_rate_label(learning_rate))


def train_fold(fold_number, items, learning_rate, epochs, torch, tools, same_building=0, keep_group_leak=False):
    from peft import LoraConfig, get_peft_model
    tokenizer, load_base = tools
    label = adapter_label(learning_rate, same_building, keep_group_leak)
    torch.manual_seed(fold_number)
    rng = random.Random(fold_number)
    model = get_peft_model(load_base(), LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                  target_modules=["query", "key", "value", "dense"], task_type="SEQ_CLS"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for parameter in trainable:
        parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    total_steps, warmup_steps = epochs * len(items), max(1, int(WARMUP_FRACTION * epochs * len(items)))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup_steps, max(0.0, (total_steps - step) / (total_steps - warmup_steps))))
    model.save_pretrained(adapter_path(label, fold_number, 0, unit="fold"))

    for epoch in range(1, epochs + 1):
        model.train()
        losses, firsts, started, peak = [], [], time.time(), 0
        for query, question, own, hard, rest, same in rng.sample(items, len(items)):
            negatives = sample_negatives(rng, hard, rest, same, same_building)
            texts = [own] + negatives
            logits = []
            for start in range(0, len(texts), MICRO_BATCH):
                chunk = texts[start:start + MICRO_BATCH]
                encoded = tokenizer([question] * len(chunk), chunk, padding=True, truncation=True, max_length=MAX_LENGTH,
                                    return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits.append(model(**encoded).logits.squeeze(-1).float())
            logits = torch.cat(logits)
            loss = -torch.log_softmax(logits, dim=0)[0]
            loss.backward()
            losses.append(loss.item())
            firsts.append(int(logits.argmax().item() == 0))
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        model.save_pretrained(adapter_path(label, fold_number, epoch, unit="fold"))
        print(f"fold {fold_number} epoch {epoch}/{epochs}: 평균 손실 {np.mean(losses):.4f}, 정답 1등 비율 {np.mean(firsts):.3f}, "
              f"{time.time() - started:.0f}초, 최대 GPU {peak:.1f}GB", flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="bge-reranker-v2-m3 LoRA 대조학습 (영상 쌍 fold별, test 영상 제외)")
    parser.add_argument("folds", nargs="*", type=int, help="기본: 전부")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--same-building", type=int, default=0,
                        help=f"오답 {NEGATIVES}개 중 같은 건물 오답 수 (기본 0 = 기존 방식)")
    parser.add_argument("--keep-group-leak", action="store_true",
                        help="test 영상과 같은 group의 영상을 빼지 않는 이전 방식 (기존 lrpair 어댑터 재현)")
    parser.add_argument("--dry", action="store_true", help="fold별 학습 질문 수만 세고 끝낸다")
    args = parser.parse_args()
    assert 0 <= args.same_building <= NEGATIVES - SB_HARD, f"--same-building은 0~{NEGATIVES - SB_HARD}"
    folds, group_gt = load_folds()
    descriptions = load_descriptions()
    frames, embeddings = load_frames()
    chosen = [fold for fold in folds if not args.folds or fold.fold in args.folds]
    print(f"어댑터: {adapter_label(args.lr, args.same_building, args.keep_group_leak)} → 재정렬기 이름 "
          f"bge-ft-lr{adapter_label(args.lr, args.same_building, args.keep_group_leak)}-ep{args.epochs}")
    prepared = []
    for fold in chosen:
        items, test_videos = fold_items(fold, group_gt, descriptions, frames, embeddings, args.same_building,
                                         args.keep_group_leak)
        line = (f"fold {fold.fold}: 제외한 test·같은 group 영상 {len(test_videos)}개, 학습 질의 영상 {len({i[0] for i in items})}개, "
                f"학습 질문 {len(items)}개")
        if args.same_building:
            per_query = {item[0]: item for item in items}.values()
            counts = np.array([len(item[5]) for item in per_query])
            short = int((counts < args.same_building).sum())
            used = np.mean([min(args.same_building, len(item[5])) for item in items])
            line += (f", 같은 건물 후보 질의당 중앙값 {np.median(counts):.0f}개(최소 {counts.min()}), "
                     f"{args.same_building}개 미만 질의 {short}개, 스텝당 같은 건물 오답 {used:.2f}/{NEGATIVES}"
                     f" = {used / NEGATIVES:.2f}")
        print(line, flush=True)
        prepared.append((fold.fold, items))
    if args.dry:
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def load_base():
        return AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()

    for number, items in prepared:
        train_fold(number, items, args.lr, args.epochs, torch, (tokenizer, load_base), args.same_building,
                   args.keep_group_leak)


if __name__ == "__main__":
    main()
