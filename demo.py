"""Demo: recommend for a user who liked a sci-fi space movie."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from recommender import UserProfile, load_items, recommend  # noqa: E402

items = load_items(Path(__file__).parent / "data" / "items.json")
user = UserProfile(user_id="demo", liked_item_ids=["m1"], tag_weights={"ai": 0.5})
print("User liked: Space Odyssey Adventure (sci-fi, space, adventure), extra interest: ai")
for rank, rec in enumerate(recommend(user, items, k=4), start=1):
    print(f"{rank}. {rec['title']}  score={rec['score']}  - {rec['reason']}")
