"""Summarize the shape of the bundled synthetic propagation tree."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path


def summarize(tree):
    children = defaultdict(list)
    for parent, child in tree["edges"]:
        children[parent].append(child)
    pending = deque([(tree["root"], 0)])
    depth_counts = Counter()
    visited = set()
    while pending:
        node, depth = pending.popleft()
        if node in visited:
            raise ValueError("The input must be a propagation tree.")
        visited.add(node)
        depth_counts[depth] += 1
        pending.extend((child, depth + 1) for child in children[node])
    if len(visited) != len(tree["edges"]) + 1:
        raise ValueError("Every branch must be reachable from the root.")
    return {
        "posts": len(visited),
        "maximum_depth": max(depth_counts),
        "maximum_width": max(depth_counts.values()),
        "leaves": sum(not children[node] for node in visited),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cascade", type=Path, nargs="?", default=Path(__file__).with_name("cascade.json"))
    args = parser.parse_args()
    tree = json.loads(args.cascade.read_text(encoding="utf-8"))
    print(json.dumps(summarize(tree), indent=2))
