from rapidfuzz.distance import Levenshtein
from collections import Counter
import re
import numpy as np

NEGATION_WORDS = {
    "not", "never", "no", "nothing", "nobody",
    "nowhere", "neither", "nor", "without"
}

def contains_negation(hypothesis):
    tokens = hypothesis.lower().split()
    return any(
        word.strip(".,!?;:") in NEGATION_WORDS or "n't" in word
        for word in tokens
    )
    
def tokenize_hypothesis(hypothesis):
    return set(re.findall(r"\b\w+(?:'\w+)?\b", hypothesis.lower()))


def calculate_levenshtein_distances(dataset):
    distances = []

    for example in dataset:
        h1 = example["hypothesis_1"].split()
        h2 = example["hypothesis_2"].split()

        distance = Levenshtein.distance(h1, h2)
        distances.append(distance)

    return {
        "mean": np.mean(distances),
        "std": np.std(distances),
        "median": np.median(distances),
        "distances": distances
    }

def calculate_lexical_bias(dataset, min_count=10):
    correct_counts = Counter()
    incorrect_counts = Counter()

    for example in dataset:
        h1 = tokenize_hypothesis(example["hypothesis_1"])
        h2 = tokenize_hypothesis(example["hypothesis_2"])

        if example["label"] == 1:
            correct_counts.update(h1)
            incorrect_counts.update(h2)
        else:
            correct_counts.update(h2)
            incorrect_counts.update(h1)

    results = {}

    for word in correct_counts.keys() | incorrect_counts.keys():
        total = correct_counts[word] + incorrect_counts[word]

        if total >= min_count:
            probability = incorrect_counts[word] / total
            pmi = np.log2(probability / 0.5) if probability > 0 else -np.inf

            results[word] = {
                "probability": probability,
                "pmi": pmi,
                "count": total
            }

    return results
