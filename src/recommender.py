"""Content-based recommender using only the Python standard library.

Idea: represent each item and each user's taste as vectors over tags,
then rank unseen items by cosine similarity. A small popularity bonus
breaks ties toward items many people liked.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Item:
    id: str
    title: str
    tags: list[str]
    popularity: float = 0.0  # 0..1


@dataclass
class UserProfile:
    user_id: str
    liked_item_ids: list[str] = field(default_factory=list)
    tag_weights: dict[str, float] = field(default_factory=dict)


def build_user_vector(user: UserProfile, items_by_id: dict[str, Item]) -> dict[str, float]:
    """Average the tags of liked items, then add explicit tag weights."""
    vector: dict[str, float] = {}
    liked = [items_by_id[i] for i in user.liked_item_ids if i in items_by_id]
    for item in liked:
        for tag in item.tags:
            vector[tag] = vector.get(tag, 0.0) + 1.0 / max(len(liked), 1)
    for tag, weight in user.tag_weights.items():
        vector[tag] = vector.get(tag, 0.0) + weight
    return vector


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(key, 0.0) for key, value in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def recommend(user: UserProfile, items: list[Item], k: int = 5,
              popularity_weight: float = 0.1) -> list[dict]:
    """Return top-k unseen items with score and a human-readable reason."""
    items_by_id = {item.id: item for item in items}
    user_vector = build_user_vector(user, items_by_id)
    seen = set(user.liked_item_ids)
    scored = []
    for item in items:
        if item.id in seen:
            continue
        item_vector = {tag: 1.0 for tag in item.tags}
        similarity = cosine_similarity(user_vector, item_vector)
        score = similarity + popularity_weight * item.popularity
        matched = sorted(set(item.tags) & set(user_vector))
        scored.append({
            "id": item.id,
            "title": item.title,
            "score": round(score, 4),
            "similarity": round(similarity, 4),
            "reason": ("Matches your interest in " + ", ".join(matched)) if matched
                      else "Popular with other users",
        })
    scored.sort(key=lambda row: (-row["score"], row["title"]))
    return scored[:k]


def load_items(path: str | Path) -> list[Item]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Item(**row) for row in rows]
