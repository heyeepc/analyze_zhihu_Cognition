
import json
import math
from collections import Counter
from itertools import combinations

from scipy.stats import chi2, fisher_exact
from statsmodels.stats.multitest import multipletests


# ======================== 配置 ========================

INPUT_CLEANED_FILE = "cleaned_answers.jsonl"
OUTPUT_NETWORK_JSON = "tag_cooccurrence_network.json"

# 网络边筛选参数：建议后续做阈值敏感性分析
MIN_COOCCUR = 20
MIN_PHI = 0.10
MAX_Q_VALUE = 0.05

# 条件概率展示参数
MIN_COND_COOCCUR = 40
MIN_COND_PROB = 0.45


# ======================== 网络分析 ========================

def compute_betweenness(
    nodes: list[str],
    adj: dict[str, dict[str, float]]
) -> dict[str, float]:
    """
    Brandes 算法计算带权无向图介数中心性。

    边权为 Phi，距离定义为 1 / Phi。
    只处理正权边。

    注意：
    无向图归一化公式为：
    原始介数 / ((n-1)*(n-2))
    """
    betweenness = {v: 0.0 for v in nodes}

    for s in nodes:
        stack = []
        pred = {w: [] for w in nodes}
        sigma = {w: 0.0 for w in nodes}
        sigma[s] = 1.0

        dist = {w: float("inf") for w in nodes}
        dist[s] = 0.0

        unvisited = set(nodes)

        # Dijkstra 最短路径
        while unvisited:
            v = min(unvisited, key=lambda u: dist[u])
            unvisited.remove(v)

            if dist[v] == float("inf"):
                break

            stack.append(v)

            for w, weight in adj[v].items():
                if w not in unvisited or weight <= 0:
                    continue

                edge_len = 1.0 / weight
                alt = dist[v] + edge_len

                if alt < dist[w] - 1e-9:
                    dist[w] = alt
                    sigma[w] = sigma[v]
                    pred[w] = [v]

                elif abs(alt - dist[w]) <= 1e-9:
                    sigma[w] += sigma[v]
                    pred[w].append(v)

        # Brandes 依赖度累积
        delta = {w: 0.0 for w in nodes}

        while stack:
            w = stack.pop()

            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (
                        sigma[v] / sigma[w]
                    ) * (1.0 + delta[w])

            if w != s:
                betweenness[w] += delta[w]

    # 无向图归一化
    n = len(nodes)
    norm_factor = (n - 1) * (n - 2) if n > 2 else 1.0

    return {
        k: round(v / norm_factor, 6)
        for k, v in betweenness.items()
    }


def calculate_association(
    n11: int,
    n10: int,
    n01: int,
    n00: int
) -> dict:
    """
    计算 Phi、Jaccard、Lift、卡方检验或 Fisher 精确检验。
    """

    n = n11 + n10 + n01 + n00

    n_a = n11 + n10
    n_b = n11 + n01

    # Phi：保留原始精度用于后续检验
    denom = math.sqrt(
        n_a
        * (n01 + n00)
        * n_b
        * (n10 + n00)
    )

    phi_raw = (
        (n11 * n00 - n10 * n01) / denom
        if denom > 0 else 0.0
    )

    # Jaccard
    union = n_a + n_b - n11
    jaccard = n11 / union if union > 0 else 0.0

    # Lift
    p_a = n_a / n if n else 0.0
    p_b = n_b / n if n else 0.0
    p_ab = n11 / n if n else 0.0

    expected_independent = p_a * p_b

    lift = (
        p_ab / expected_independent
        if expected_independent > 0 else 0.0
    )

    # 判断是否需要使用 Fisher 精确检验
    row1 = n11 + n10
    row2 = n01 + n00
    col1 = n11 + n01
    col2 = n10 + n00

    expected_counts = [
        row1 * col1 / n,
        row1 * col2 / n,
        row2 * col1 / n,
        row2 * col2 / n
    ] if n else []

    min_expected = min(expected_counts) if expected_counts else 0.0

    if min_expected < 5:
        _, p_value = fisher_exact(
            [[n11, n10], [n01, n00]],
            alternative="two-sided"
        )
        test_method = "fisher_exact"
    else:
        chi2_value = n * (phi_raw ** 2)
        p_value = chi2.sf(chi2_value, df=1)
        test_method = "pearson_chi2"

    return {
        "phi_raw": phi_raw,
        "phi": round(phi_raw, 4),
        "jaccard": round(jaccard, 4),
        "lift": round(lift, 4),
        "chi2": round(
            n * (phi_raw ** 2), 6
        ),
        "p_value": float(p_value),
        "test_method": test_method,
        "min_expected_count": round(min_expected, 4)
    }


# ======================== 主程序 ========================

def main():

    docs_tags: list[set[str]] = []
    all_tags_set = set()

    # 读取数据
    with open(INPUT_CLEANED_FILE, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"警告：第 {line_number} 行 JSON 解析失败，跳过")
                continue

            if item.get("bucket") != "valid_human":
                continue

            tags = {
                tag for tag in (item.get("cognitive_tags") or [])
                if isinstance(tag, str) and tag.strip()
            }

            docs_tags.append(tags)
            all_tags_set.update(tags)

    n_docs = len(docs_tags)
    nodes = sorted(all_tags_set)

    if n_docs == 0 or not nodes:
        print("没有可用于分析的有效样本或标签。")
        return

    print("=" * 76)
    print(f"有效回答数：{n_docs}")
    print(f"标签数量：{len(nodes)}")
    print(f"标签组合数：{len(nodes) * (len(nodes) - 1) // 2}")

    # 统计单标签和共现次数
    single_counts = Counter()
    pair_counts = Counter()

    for tags in docs_tags:
        for tag in tags:
            single_counts[tag] += 1

        for a, b in combinations(sorted(tags), 2):
            pair_counts[(a, b)] += 1

    # 初始化矩阵
    cooccur_matrix = {
        a: {b: 0 for b in nodes} for a in nodes
    }
    cond_prob_matrix = {
        a: {b: 0.0 for b in nodes} for a in nodes
    }
    jaccard_matrix = {
        a: {b: 0.0 for b in nodes} for a in nodes
    }
    phi_matrix = {
        a: {b: 0.0 for b in nodes} for a in nodes
    }
    lift_matrix = {
        a: {b: 0.0 for b in nodes} for a in nodes
    }

    pair_records = []

    # ======================== 计算所有标签组合 ========================

    for a, b in combinations(nodes, 2):

        n_a = single_counts[a]
        n_b = single_counts[b]

        n11 = pair_counts[(a, b)]
        n10 = n_a - n11
        n01 = n_b - n11
        n00 = n_docs - n11 - n10 - n01

        result = calculate_association(
            n11, n10, n01, n00
        )

        p_b_given_a = n11 / n_a if n_a else 0.0
        p_a_given_b = n11 / n_b if n_b else 0.0

        # 填充对称矩阵
        cooccur_matrix[a][b] = n11
        cooccur_matrix[b][a] = n11

        cond_prob_matrix[a][b] = round(p_b_given_a, 4)
        cond_prob_matrix[b][a] = round(p_a_given_b, 4)

        jaccard_matrix[a][b] = result["jaccard"]
        jaccard_matrix[b][a] = result["jaccard"]

        phi_matrix[a][b] = result["phi"]
        phi_matrix[b][a] = result["phi"]

        lift_matrix[a][b] = result["lift"]
        lift_matrix[b][a] = result["lift"]

        pair_records.append({
            "tag_a": a,
            "tag_b": b,
            "count_a": n_a,
            "count_b": n_b,
            "cooccur": n11,
            "p_b_given_a": round(p_b_given_a, 4),
            "p_a_given_b": round(p_a_given_b, 4),
            **result
        })

    # 对角线
    for tag in nodes:
        count = single_counts[tag]

        cooccur_matrix[tag][tag] = count
        cond_prob_matrix[tag][tag] = 1.0
        jaccard_matrix[tag][tag] = 1.0
        phi_matrix[tag][tag] = 1.0
        lift_matrix[tag][tag] = 1.0

    # ======================== BH 多重比较校正 ========================

    p_values = [r["p_value"] for r in pair_records]

    reject, q_values, _, _ = multipletests(
        p_values,
        alpha=MAX_Q_VALUE,
        method="fdr_bh"
    )

    for rec, q_value, is_significant in zip(
        pair_records, q_values, reject
    ):
        rec["q_value_bh"] = float(q_value)
        rec["significant_bh"] = bool(is_significant)
        rec["raw_p_lt_0_05"] = rec["p_value"] < 0.05

    # ======================== 网络构建 ========================

    adj = {v: {} for v in nodes}
    network_edges = []

    for rec in pair_records:
        if (
            rec["phi"] > 0
            and rec["phi"] >= MIN_PHI
            and rec["cooccur"] >= MIN_COOCCUR
            and rec["significant_bh"]
        ):
            a = rec["tag_a"]
            b = rec["tag_b"]
            weight = rec["phi"]

            adj[a][b] = weight
            adj[b][a] = weight

            network_edges.append(rec)

    # 负向关联
    negative_associations = [
        r for r in pair_records
        if r["phi"] < 0
    ]

    # 中心性
    betweenness = compute_betweenness(nodes, adj)

    network_nodes = []

    for v in nodes:
        weighted_degree = sum(adj[v].values())

        network_nodes.append({
            "tag": v,
            "doc_count": single_counts[v],
            "coverage": round(single_counts[v] / n_docs, 4),
            "degree": len(adj[v]),
            "weighted_degree_phi": round(weighted_degree, 4),
            "betweenness_centrality": betweenness[v]
        })

    network_nodes.sort(
        key=lambda x: x["weighted_degree_phi"],
        reverse=True
    )

    # ======================== 输出一：正向关联 ========================

    print("\n【一、正向关联 Top 12（按 Phi 排序）】")

    pos_sorted = sorted(
        pair_records,
        key=lambda x: x["phi"],
        reverse=True
    )[:12]

    for r in pos_sorted:
        sig = "*" if r["significant_bh"] else " "

        print(
            f"  {r['tag_a']:<16} <-> {r['tag_b']:<16} | "
            f"Phi={r['phi']:+.3f}{sig} | "
            f"Lift={r['lift']:.3f} | "
            f"Jaccard={r['jaccard']:.3f} | "
            f"共现={r['cooccur']:3d} | "
            f"q={r['q_value_bh']:.4g}"
        )

    # ======================== 输出二：负向关联 ========================

    print("\n【二、负向关联 Top 8】")

    neg_sorted = sorted(
        negative_associations,
        key=lambda x: x["phi"]
    )[:8]

    for r in neg_sorted:
        sig = "*" if r["significant_bh"] else " "

        print(
            f"  {r['tag_a']:<16} <-> {r['tag_b']:<16} | "
            f"Phi={r['phi']:+.3f}{sig} | "
            f"共现={r['cooccur']:3d} | "
            f"q={r['q_value_bh']:.4g}"
        )

    # ======================== 输出三：条件概率 ========================

    print(
        f"\n【三、条件概率路径 "
        f"(P(B|A) >= {MIN_COND_PROB}, "
        f"共现 >= {MIN_COND_COOCCUR})】"
    )

    cond_paths = []

    for r in pair_records:
        if r["cooccur"] < MIN_COND_COOCCUR:
            continue

        if r["p_b_given_a"] >= MIN_COND_PROB:
            cond_paths.append((
                r["tag_a"],
                r["tag_b"],
                r["p_b_given_a"],
                r["cooccur"]
            ))

        if r["p_a_given_b"] >= MIN_COND_PROB:
            cond_paths.append((
                r["tag_b"],
                r["tag_a"],
                r["p_a_given_b"],
                r["cooccur"]
            ))

    cond_paths.sort(key=lambda x: x[2], reverse=True)

    for src, dst, prob, cnt in cond_paths[:12]:
        print(
            f"  P({dst} | {src}) = {prob:.1%} "
            f"(共现 {cnt} 篇)"
        )

    # ======================== 输出四：网络节点 ========================

    print(
        f"\n【四、正向关联网络拓扑 "
        f"(共 {len(network_edges)} 条边)】"
    )

    for info in network_nodes:
        print(
            f"  - {info['tag']:<18}: "
            f"频次={info['doc_count']:3d} | "
            f"覆盖率={info['coverage']:.1%} | "
            f"连边数={info['degree']:2d} | "
            f"加权度={info['weighted_degree_phi']:.3f} | "
            f"介数={info['betweenness_centrality']:.4f}"
        )

    # ======================== 输出五：标签覆盖率 ========================

    print("\n【五、标签覆盖率】")

    for tag in sorted(
        nodes,
        key=lambda t: single_counts[t],
        reverse=True
    ):
        count = single_counts[tag]
        print(
            f"  {tag:<18}: {count:4d} / {n_docs} "
            f"({count / n_docs:.1%})"
        )

    # ======================== 导出 JSON ========================

    payload = {
        "total_valid_docs": n_docs,
        "tag_count": len(nodes),

        "config": {
            "min_cooccur": MIN_COOCCUR,
            "min_phi": MIN_PHI,
            "max_q_value": MAX_Q_VALUE,
            "multiple_testing": "Benjamini-Hochberg FDR",
            "network_edge_rule": (
                "phi > 0 AND phi >= MIN_PHI "
                "AND cooccur >= MIN_COOCCUR "
                "AND significant_bh"
            ),
            "distance_rule": "edge_length = 1 / phi",
        },

        "nodes": network_nodes,

        "network_edges": sorted(
            network_edges,
            key=lambda x: x["phi"],
            reverse=True
        ),

        "all_pairs": sorted(
            pair_records,
            key=lambda x: x["phi"],
            reverse=True
        ),

        "negative_associations": neg_sorted,

        "conditional_paths": [
            {
                "source": src,
                "target": dst,
                "probability": prob,
                "cooccur": cnt
            }
            for src, dst, prob, cnt in cond_paths
        ],

        "matrices": {
            "labels": nodes,
            "cooccurrence_count": cooccur_matrix,
            "conditional_probability_P_B_given_A": cond_prob_matrix,
            "jaccard_similarity": jaccard_matrix,
            "phi_coefficient": phi_matrix,
            "lift": lift_matrix
        }
    }

    with open(
        OUTPUT_NETWORK_JSON,
        "w",
        encoding="utf-8"
    ) as out:
        json.dump(
            payload,
            out,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 76)
    print(f"完整分析结果已导出：{OUTPUT_NETWORK_JSON}")
    print(f"正向网络边：{len(network_edges)}")
    print(f"全部标签组合：{len(pair_records)}")
    print("=" * 76)


if __name__ == "__main__":
    main()
