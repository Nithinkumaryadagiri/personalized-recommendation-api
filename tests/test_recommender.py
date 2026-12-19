import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from recommender import Item, UserProfile, cosine_similarity, recommend  # noqa: E402

ITEMS = [
    Item("a", "Space Film", ["sci-fi", "space"], 0.5),
    Item("b", "Galaxy Film", ["sci-fi", "space"], 0.5),
    Item("c", "Cooking Show", ["food"], 0.9),
]


class TestRecommender(unittest.TestCase):
    def test_cosine_identical_is_one(self):
        self.assertAlmostEqual(cosine_similarity({"x": 1}, {"x": 1}), 1.0)

    def test_cosine_disjoint_is_zero(self):
        self.assertEqual(cosine_similarity({"x": 1}, {"y": 1}), 0.0)

    def test_recommend_excludes_seen_and_ranks_similar_first(self):
        results = recommend(UserProfile("u", ["a"]), ITEMS, k=2)
        self.assertEqual([r["id"] for r in results], ["b", "c"])

    def test_empty_profile_falls_back_to_popularity(self):
        results = recommend(UserProfile("u"), ITEMS, k=1)
        self.assertEqual(results[0]["id"], "c")


if __name__ == "__main__":
    unittest.main()
