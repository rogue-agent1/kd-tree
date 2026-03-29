import argparse, random, math, json

class KDNode:
    def __init__(self, point, left=None, right=None, axis=0):
        self.point = point; self.left = left; self.right = right; self.axis = axis

def build(points, depth=0, k=2):
    if not points: return None
    axis = depth % k
    points.sort(key=lambda p: p[axis])
    mid = len(points) // 2
    return KDNode(points[mid], build(points[:mid], depth+1, k), build(points[mid+1:], depth+1, k), axis)

def nearest(root, target, k=2, best=None, best_dist=float("inf")):
    if not root: return best, best_dist
    d = math.sqrt(sum((a-b)**2 for a, b in zip(root.point, target)))
    if d < best_dist: best, best_dist = root.point, d
    axis = root.axis
    diff = target[axis] - root.point[axis]
    close = root.left if diff < 0 else root.right
    far = root.right if diff < 0 else root.left
    best, best_dist = nearest(close, target, k, best, best_dist)
    if abs(diff) < best_dist:
        best, best_dist = nearest(far, target, k, best, best_dist)
    return best, best_dist

def range_search(root, low, high, k=2, results=None):
    if results is None: results = []
    if not root: return results
    if all(low[i] <= root.point[i] <= high[i] for i in range(k)):
        results.append(root.point)
    axis = root.axis
    if low[axis] <= root.point[axis]: range_search(root.left, low, high, k, results)
    if high[axis] >= root.point[axis]: range_search(root.right, low, high, k, results)
    return results

def main():
    p = argparse.ArgumentParser(description="k-d tree")
    p.add_argument("--demo", action="store_true")
    p.add_argument("-n", "--points", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.demo:
        random.seed(args.seed)
        points = [(random.uniform(0,100), random.uniform(0,100)) for _ in range(args.points)]
        tree = build(points)
        query = (50.0, 50.0)
        nn, dist = nearest(tree, query)
        print(f"Points: {len(points)}")
        print(f"Nearest to {query}: {nn} (dist={dist:.2f})")
        box_results = range_search(tree, (25, 25), (75, 75))
        print(f"Points in [25,75]x[25,75]: {len(box_results)}")
        for pt in box_results: print(f"  {pt[0]:.1f}, {pt[1]:.1f}")
    else: p.print_help()

if __name__ == "__main__":
    main()
