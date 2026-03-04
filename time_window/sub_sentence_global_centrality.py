import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def collect_video_sub_sentences(video_item: dict) -> list[tuple[int, int, str]]:
    """收集单个视频内所有 sub-sentence，返回 (seg_idx, sub_idx, text) 列表。"""
    entries = []
    for seg_idx, seg in enumerate(video_item.get("segments", [])):
        for sub_idx, sub in enumerate(seg.get("sub_sentences_with_ts", []) or []):
            text = (sub.get("text") or "").strip()
            if text:
                entries.append((seg_idx, sub_idx, text))
    return entries


def compute_contribution_scores(embeddings: np.ndarray) -> np.ndarray:
    """
    Leave-one-out 信息增益贡献度：
      IG_i = 1 - cos(g, g_-i)
    其中 g 为全量全局向量，g_-i 为去掉第 i 条后的全局向量。
    """
    n = embeddings.shape[0]
    if n == 0:
        return np.array([], dtype=np.float32)
    if n == 1:
        return np.array([1.0], dtype=np.float32)

    mean_vec = embeddings.mean(axis=0)
    mean_norm = np.linalg.norm(mean_vec)
    if mean_norm > 0:
        g = mean_vec / mean_norm
    else:
        g = mean_vec

    sum_vec = embeddings.sum(axis=0)
    scores = np.zeros(n, dtype=np.float32)

    for i in range(n):
        loo_mean = (sum_vec - embeddings[i]) / (n - 1)  # 去掉第 i 条后的平均向量
        loo_norm = np.linalg.norm(loo_mean)
        if loo_norm > 0:
            g_minus_i = loo_mean / loo_norm
            cos_val = float(np.dot(g, g_minus_i))
            scores[i] = 1.0 - cos_val
        else:
            scores[i] = 0.0

    return scores


def minmax_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """将一组分数做 min-max 归一化到 [0, 1]。"""
    if arr.size == 0:
        return arr
    a_min = float(np.min(arr))
    a_max = float(np.max(arr))
    if a_max - a_min < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - a_min) / (a_max - a_min + eps)).astype(np.float32)


def linear_gate(scores: np.ndarray, decay: float = 0.4, low_pct: float = 20.0, high_pct: float = 50.0) -> np.ndarray:
    """
    线性门控：
      A <= tau_low  -> g = decay
      A >= tau_high -> g = 1
      中间线性插值
    """
    if scores.size == 0:
        return scores

    tau_low = float(np.percentile(scores, low_pct))
    tau_high = float(np.percentile(scores, high_pct))

    if tau_high <= tau_low:
        return np.ones_like(scores, dtype=np.float32)

    g = np.empty_like(scores, dtype=np.float32)
    for i, a in enumerate(scores):
        if a <= tau_low:
            g[i] = float(decay)
        elif a >= tau_high:
            g[i] = 1.0
        else:
            g[i] = float(decay + (1.0 - decay) * (a - tau_low) / (tau_high - tau_low))
    return g


def attach_global_centrality(
    data: list[dict],
    model_name: str,
    batch_size: int = 64,
    beta: float = 0.7,
    decay: float = 0.4,
):
    """
    对每个视频：
    1) 计算全部 sub-sentence embedding
    2) 均值池化得到全局向量（并归一化）
    3) 计算中心性 sims
    4) 计算贡献度 contributions
    5) 用中心性做软门控：contributions_gated = contributions * gate
    6) 将中心性与门控后贡献度分别归一化
    7) 融合：fused = beta * contribution_norm + (1-beta) * centrality_norm
    """
    model = SentenceTransformer(model_name)
    print(f"[Centrality] Loaded model: {model_name}")

    for video_item in data:
        video_id = video_item.get("video_id", "<unknown>")
        entries = collect_video_sub_sentences(video_item)

        if not entries:
            print(f"[Centrality] video={video_id} 无可用 sub-sentence")
            continue

        texts = [x[2] for x in entries]
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        # 1) 先对该视频内所有 sub-sentence 向量做平均池化，得到“视频全局语义向量”
        global_vec = embeddings.mean(axis=0)

        # 2) 计算全局向量的 L2 范数（向量长度）
        norm = np.linalg.norm(global_vec)

        # 3) 做 L2 归一化，把全局向量长度变成 1，便于后续余弦相似度计算
        #    （如果 norm==0，说明向量异常，避免除零）
        if norm > 0:
            global_vec = global_vec / norm

        # 4) 因为 embeddings 已经是归一化向量，global_vec 也归一化了，
        #    点积就等价于余弦相似度：每个 sub-sentence 与视频全局向量的相似度
        sims = embeddings @ global_vec

        # 5) 使用 leave-one-out 信息增益计算每条 sub-sentence 的贡献度
        contributions = compute_contribution_scores(embeddings)

        # print(f"[Centrality] sim_range=[{np.min(sims):.4f}, {np.max(sims):.4f}]")
        # print(f"[Centrality] P20={np.percentile(sims,20):.4f}, P50={np.percentile(sims,50):.4f}")

        # 门控
        gates = linear_gate(sims, decay=decay, low_pct=20.0, high_pct=50.0)
        contributions_gated = contributions * gates

        # 归一化两个分数
        centrality_norm = minmax_normalize(sims)
        contribution_norm = minmax_normalize(contributions_gated)

        fused_scores = beta * contribution_norm + (1.0 - beta) * centrality_norm

        print(f"\n[Centrality] video={video_id} | sub_sentence_count={len(entries)}")
        print(f"[Centrality] global_vec_norm={np.linalg.norm(global_vec):.4f}")
        print(f"[Fusion] beta={beta:.2f}, decay={decay:.2f}, tau_low=P20, tau_high=P50")

        for (seg_idx, sub_idx, text), sim, contrib, gate, c_norm, contrib_norm_val, fused in zip(
            entries,
            sims,
            contributions,
            gates,
            centrality_norm,
            contribution_norm,
            fused_scores,
        ):
            sim_val = float(sim)
            contrib_val = float(contrib)
            gate_val = float(gate)
            c_norm_val = float(c_norm)
            contrib_norm_float = float(contrib_norm_val)
            fused_val = float(fused)

            target = video_item["segments"][seg_idx]["sub_sentences_with_ts"][sub_idx]
            target["global_centrality"] = round(sim_val, 6)   #round控制保留的小数位数
            target["contribution"] = round(contrib_val, 8)
            target["gate"] = round(gate_val, 6)
            target["contribution_gated"] = round(float(contrib_val * gate_val), 8)
            target["centrality_norm"] = round(c_norm_val, 6)
            target["contribution_norm"] = round(contrib_norm_float, 6)
            target["fused_score"] = round(fused_val, 6)

            preview = text if len(text) <= 45 else text[:45] + "..."
            print(
                f"[Fusion] seg={seg_idx:02d} sub={sub_idx:02d} "
                f"sim={sim_val:.4f} c_norm={c_norm_val:.4f} "
                f"contrib={contrib_val:.8f} gate={gate_val:.3f} contrib_norm={contrib_norm_float:.4f} "
                f"fused={fused_val:.4f} | {preview}"
            )


def main():
    parser = argparse.ArgumentParser(description="计算每个 sub-sentence 的全局中心性、贡献度并融合")
    parser.add_argument("--input", type=Path, default=Path("../asr_out/time_window_segmented.sub_ts.json"))
    parser.add_argument("--output", type=Path, default=Path("../asr_out/time_window_segmented.sub_ts.centrality.json"))
    parser.add_argument("--bge-model", type=str, default="BAAI/bge-large-zh-v1.5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.7, help="融合权重：贡献度占比")
    parser.add_argument("--decay", type=float, default=0.4, help="线性门控低端衰减系数")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")

    data = json.loads(args.input.read_text(encoding="utf-8"))
    attach_global_centrality(
        data=data,
        model_name=args.bge_model,
        batch_size=args.batch_size,
        beta=args.beta,
        decay=args.decay,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote: {args.output}")


if __name__ == "__main__":
    main()
