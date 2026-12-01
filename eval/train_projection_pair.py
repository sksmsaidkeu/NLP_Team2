"""영상 쌍 k-fold: 고정된 프레임 임베딩(기본 dinov2) 위에 작은 투영층을 fold마다 학습해 fold별 임베딩 파일로 저장한다.
투영층: z = normalize(x + B·A·x), A: 차원→RANK, B: RANK→차원, B를 0으로 시작해서 학습 전(에폭 0)은 원래 임베딩과 똑같다.
손실: 학습 프레임 전체를 한 배치로 넣는 supervised contrastive. 정답 = 같은 group의 다른 영상 프레임, 같은 영상의 다른 프레임은
정답·오답 모두에서 뺀다(실제 과제는 다른 영상끼리 맞히기). 같은 건물 다른 장소·다른 건물 프레임은 모두 오답으로 들어간다.
누수 차단 (finetune_reranker_pair.py의 lrpairg와 같은 규칙): fold f의 test 쌍 영상(질의·지식), 그 영상과 같은 group의 영상,
설명 텍스트가 이들과 같은 영상은 학습에서 모두 뺀다. 평가 때는 이 영상들도 학습한 투영층을 지나 DB·질의로 쓰인다.
에폭 고르기 (test를 보지 않음): 학습 group의 VAL_FRACTION을 떼어 내부 검증(검증 영상을 질의로, 학습 가능 영상 전체를 후보로 한
같은 group Hit@1)이 가장 높은 에폭(동점이면 가장 이른 것, 0 포함)을 고른 뒤, 학습 group 전체로 그 에폭만큼 다시 학습한다.
설정(12/1 확정, test 결과를 보고 바꾸지 않음): RANK 32, 온도 0.1, AdamW lr 1e-3, 최대 100에폭(1에폭 = 전체 배치 1스텝), seed = fold.
실행: python eval/train_projection_pair.py [fold ...] [--embeddings dinov2] [--max-epochs 100]
결과: data/frame_embeddings_<임베딩>proj-r32[-e<최대 에폭>]_fold<f>.npz (기본 설정이면 dinov2proj-r32), 평가는 --embeddings 그 이름
"""
import argparse
import random

import numpy as np
import pandas as pd

from data_loading import DEFAULT_EMBEDDINGS, fold_embeddings_path, load_descriptions, load_frames
from kfold_common import PAIR_SPLITS_PATH, load_folds

RANK = 32
TEMPERATURE = 0.1
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
VAL_FRACTION = 0.2


def video_groups():
    """{영상: group} (쌍에 나오는 영상만)."""
    splits = pd.read_csv(PAIR_SPLITS_PATH, encoding="utf-8-sig")
    groups = {}
    for column in ("query", "knowledge"):
        for video, group in zip(splits[column], splits["group"]):
            assert groups.setdefault(video, group) == group, f"{video}가 group 두 개에 있다"
    return groups


def train_videos_of(fold, group_gt, descriptions, all_videos):
    """학습에 쓸 수 있는 영상 (test 쌍 영상 + 같은 group + 설명 텍스트가 같은 영상을 뺀 것)과 뺀 영상."""
    blocked = set(fold.test["query"]) | set(fold.test["knowledge"])
    blocked |= {video for test_video in sorted(blocked) for video in group_gt.get(test_video, ())}
    texts = set(descriptions.loc[sorted(blocked), "place_description"])
    blocked |= {video for video in all_videos if descriptions.at[video, "place_description"] in texts}
    return sorted(set(all_videos) - blocked), blocked


def labels_of(videos, groups):
    """영상마다 정수 label: 같은 group이면 같은 값, 쌍에 없는 영상은 자기만의 값."""
    names = {}
    return np.array([names.setdefault(groups.get(video, "solo:" + video), len(names)) for video in videos])


class Projection:
    def __init__(self, torch, dim, seed):
        torch.manual_seed(seed)
        self.torch = torch
        self.a = torch.nn.Linear(dim, RANK, bias=False)
        self.b = torch.nn.Linear(RANK, dim, bias=False)
        torch.nn.init.zeros_(self.b.weight)

    def parameters(self):
        return list(self.a.parameters()) + list(self.b.parameters())

    def __call__(self, x):
        return self.torch.nn.functional.normalize(x + self.b(self.a(x)), dim=1)


def supcon_loss(torch, z, labels, videos):
    """labels·videos: 프레임마다 group label·영상 번호 (torch 텐서). 정답이 있는 앵커만 평균."""
    logits = z @ z.T / TEMPERATURE
    same_video = videos[:, None] == videos[None, :]  # 자기 자신 포함
    positive = (labels[:, None] == labels[None, :]) & ~same_video
    logits = logits.masked_fill(same_video, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    has = positive.any(dim=1)
    per_anchor = -(log_prob.masked_fill(~positive, 0).sum(dim=1) / positive.sum(dim=1).clamp(min=1))
    return per_anchor[has].mean()


def group_hit1(z, frame_video, frame_label, query_videos, candidate_videos):
    """질의 영상의 프레임마다 후보 영상(자기 제외)을 최대 코사인으로 정렬해 1위가 같은 label이면 맞음 → 프레임 → 영상 평균."""
    candidate_videos = np.array(sorted(candidate_videos))
    columns = [np.where(frame_video == video)[0] for video in candidate_videos]
    label_of = {video: frame_label[frame_video == video][0] for video in candidate_videos}
    hits = []
    for video in sorted(query_videos):
        rows = np.where(frame_video == video)[0]
        similarity = z[rows] @ z.T
        scores = np.stack([similarity[:, column].max(axis=1) for column in columns], axis=1)
        scores[:, candidate_videos == video] = -np.inf
        top = candidate_videos[scores.argmax(axis=1)]
        hits.append(np.mean([label_of[t] == label_of[video] for t in top]))
    return float(np.mean(hits))


def fit(torch, x, labels, videos, epochs, seed, evaluate=None):
    """x·labels·videos: 학습 프레임. evaluate(model)이 있으면 에폭 0~epochs의 값 목록도 돌려준다."""
    model = Projection(torch, x.shape[1], seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    curve = [evaluate(model)] if evaluate else []
    losses = []
    for _ in range(epochs):
        loss = supcon_loss(torch, model(x), labels, videos)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if evaluate:
            curve.append(evaluate(model))
    return model, losses, curve


def train_fold(torch, fold, group_gt, groups, descriptions, frames, embeddings, max_epochs, name):
    frame_video = frames.video_id.to_numpy()
    all_videos = sorted(set(frame_video))
    train_videos, blocked = train_videos_of(fold, group_gt, descriptions, all_videos)
    test_videos = set(fold.test["query"]) | set(fold.test["knowledge"])
    assert not set(train_videos) & test_videos and not set(train_videos) & blocked
    assert all(not group_gt.get(video, set()) & test_videos for video in train_videos), "test 영상과 같은 group이 학습에 있다"
    frame_label = labels_of(list(frame_video), groups)

    # 내부 검증: 학습 영상이 2개 이상인 group 중 VAL_FRACTION을 떼어 낸다
    train_groups = sorted({groups[video] for video in train_videos if video in groups})
    multi = [group for group in train_groups if sum(groups.get(video) == group for video in train_videos) >= 2]
    val_groups = set(random.Random(fold.fold).sample(multi, max(1, round(len(multi) * VAL_FRACTION))))
    val_videos = [video for video in train_videos if groups.get(video) in val_groups]
    fit_videos = [video for video in train_videos if groups.get(video) not in val_groups]

    def tensors(videos):
        rows = np.where(np.isin(frame_video, videos))[0]
        return (torch.tensor(embeddings[rows]), torch.tensor(frame_label[rows]),
                torch.tensor(pd.factorize(frame_video[rows])[0]))

    x_all = torch.tensor(embeddings)
    allowed = np.isin(frame_video, train_videos)

    def evaluate(model):
        with torch.no_grad():
            z = model(x_all).numpy()
        return group_hit1(z[allowed], frame_video[allowed], frame_label[allowed], val_videos, train_videos)

    _, _, curve = fit(torch, *tensors(fit_videos), max_epochs, fold.fold, evaluate)
    best_epoch = int(np.argmax(curve))  # 동점이면 가장 이른 에폭
    model, losses, _ = fit(torch, *tensors(train_videos), best_epoch, fold.fold)
    with torch.no_grad():
        projected = model(x_all).numpy().astype(np.float32)
    np.savez(fold_embeddings_path(name, fold.fold), embeddings=projected, video_id=frame_video.astype(str),
             frame_idx=frames.frame_idx.to_numpy())
    moved = float(np.mean(np.sum(projected * embeddings, axis=1)))
    print(f"fold {fold.fold}: 학습 영상 {len(train_videos)}개(프레임 {allowed.sum()}), 뺀 영상 {len(blocked)}개, "
          f"검증 group {len(val_groups)}개(영상 {len(val_videos)}), 검증 Hit@1 에폭0 {curve[0]:.3f} → 최고 {max(curve):.3f} "
          f"(에폭 {best_epoch}), 전체 재학습 손실 {losses[0] if losses else float('nan'):.3f}→{losses[-1] if losses else float('nan'):.3f}, "
          f"원래 임베딩과 평균 코사인 {moved:.4f}", flush=True)
    print(f"  검증 곡선(10에폭마다): {' '.join(f'{value:.3f}' for value in curve[::10])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="fold별 투영층 학습 (영상 쌍 k-fold)")
    parser.add_argument("folds", nargs="*", type=int, help="학습할 fold (기본: 전부)")
    parser.add_argument("--embeddings", default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="0이면 학습 없이 원래 임베딩 그대로 저장 (검사용)")
    args = parser.parse_args()
    name = f"{args.embeddings}proj-r{RANK}" + ("" if args.max_epochs == MAX_EPOCHS else f"-e{args.max_epochs}")

    import torch
    torch.use_deterministic_algorithms(True)
    folds, group_gt = load_folds()
    groups = video_groups()
    descriptions = load_descriptions()
    frames, embeddings = load_frames(args.embeddings)
    print(f"임베딩 {args.embeddings} {embeddings.shape}, 저장 이름 {name}, RANK {RANK}, 온도 {TEMPERATURE}, lr {LEARNING_RATE}, "
          f"최대 {args.max_epochs}에폭", flush=True)
    for fold in folds:
        if not args.folds or fold.fold in args.folds:
            train_fold(torch, fold, group_gt, groups, descriptions, frames, embeddings.astype(np.float32), args.max_epochs, name)


if __name__ == "__main__":
    main()
