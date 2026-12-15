"""Compare popularity and profile-based recommendation lists."""
import argparse
import os

from models.cold_start import ColdStartRecommender
from pipeline import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(config.data_dir(), "cold_start_experiment", "cold_start.pkl"))
    parser.add_argument("--likes", default="I like science fiction, especially The Matrix.")
    parser.add_argument("--dislikes", default="I don't like horror.")
    args = parser.parse_args()
    model = ColdStartRecommender.load(args.model)
    profile = {"self_description_likes":args.likes, "self_description_dislikes":args.dislikes}
    generic, personalized = model.recommend(), model.recommend(profile)
    print("Likes:", args.likes)
    print("Dislikes:", args.dislikes)
    print("\nPopular baseline -> Profile-based recommendations")
    for i, (left, right) in enumerate(zip(generic, personalized), 1):
        print(f"{i:2}. {left.replace('+', ' '):46} -> {right.replace('+', ' ')}")
    print("\nChanged positions:", sum(a != b for a,b in zip(generic, personalized)))


if __name__ == "__main__":
    main()
