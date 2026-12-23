"""Stage 3: explanation-aware, diversity-penalised ranking."""
from __future__ import annotations


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    return [0.5] * len(values) if high == low else [(v - low) / (high - low) for v in values]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def rank_candidates(ids, scores, qualities, categories, alpha, beta, gamma) -> list[dict]:
    """Greedy selection maximising alpha*norm(s) + beta*q - gamma*max_jaccard(selected)."""
    remaining = {i: (n, q) for i, n, q in zip(ids, minmax(list(scores)), qualities)}
    penalty = {i: 0.0 for i in ids}
    ranked = []
    while remaining:
        best = max(remaining, key=lambda i: (alpha * remaining[i][0] + beta * remaining[i][1]
                                              - gamma * penalty[i]))
        norm, quality = remaining.pop(best)
        ranked.append({"item": best, "final_score": alpha * norm + beta * quality - gamma * penalty[best],
                       "relevance": norm, "quality": quality, "diversity_penalty": penalty[best]})
        for other in remaining:
            penalty[other] = max(penalty[other], jaccard(categories[best], categories[other]))
    return ranked
