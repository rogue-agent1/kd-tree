#!/usr/bin/env python3
"""kd_tree - K-D tree for spatial search (nearest neighbor, range query, KNN).

Usage: python kd_tree.py [--dims D] [--points N]
"""
import sys, math, random, heapq

class KDNode:
    __slots__ = ('point','left','right','axis')
    def __init__(self, point, left=None, right=None, axis=0):
        self.point = point; self.left = left; self.right = right; self.axis = axis

def build_kdtree(points, depth=0, dims=2):
    if not points: return None
    axis = depth % dims
    points.sort(key=lambda p: p[axis])
    mid = len(points) // 2
    return KDNode(
        points[mid],
        build_kdtree(points[:mid], depth+1, dims),
        build_kdtree(points[mid+1:], depth+1, dims),
        axis
    )

def dist_sq(a, b):
    return sum((ai-bi)**2 for ai,bi in zip(a,b))

def nearest(node, target, best=None, best_dist=float('inf')):
    if node is None: return best, best_dist
    d = dist_sq(node.point, target)
    if d < best_dist:
        best, best_dist = node.point, d
    diff = target[node.axis] - node.point[node.axis]
    close = node.left if diff <= 0 else node.right
    far = node.right if diff <= 0 else node.left
    best, best_dist = nearest(close, target, best, best_dist)
    if diff*diff < best_dist:
        best, best_dist = nearest(far, target, best, best_dist)
    return best, best_dist

def knn(node, target, k, heap=None):
    if heap is None: heap = []
    if node is None: return heap
    d = dist_sq(node.point, target)
    if len(heap) < k:
        heapq.heappush(heap, (-d, node.point))
    elif d < -heap[0][0]:
        heapq.heapreplace(heap, (-d, node.point))
    diff = target[node.axis] - node.point[node.axis]
    close = node.left if diff <= 0 else node.right
    far = node.right if diff <= 0 else node.left
    knn(close, target, k, heap)
    worst = -heap[0][0] if len(heap) == k else float('inf')
    if diff*diff < worst:
        knn(far, target, k, heap)
    return heap

def range_search(node, lo, hi, results=None):
    if results is None: results = []
    if node is None: return results
    if all(l <= p <= h for l,p,h in zip(lo, node.point, hi)):
        results.append(node.point)
    if node.point[node.axis] >= lo[node.axis]:
        range_search(node.left, lo, hi, results)
    if node.point[node.axis] <= hi[node.axis]:
        range_search(node.right, lo, hi, results)
    return results

def tree_depth(node):
    if node is None: return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))

def main():
    dims, n = 2, 100
    for i,a in enumerate(sys.argv[1:]):
        if a == "--dims" and i+2<=len(sys.argv[1:]): dims = int(sys.argv[i+2])
        if a == "--points" and i+2<=len(sys.argv[1:]): n = int(sys.argv[i+2])
    points = [tuple(random.uniform(0,100) for _ in range(dims)) for _ in range(n)]
    tree = build_kdtree(list(points), dims=dims)
    print(f"KD-Tree: {n} points, {dims}D, depth={tree_depth(tree)}")
    query = tuple(random.uniform(0,100) for _ in range(dims))
    nn, d = nearest(tree, query)
    print(f"\nNearest to {tuple(f'{v:.1f}' for v in query)}:")
    print(f"  {tuple(f'{v:.1f}' for v in nn)}, dist={math.sqrt(d):.4f}")
    # Brute-force verify
    bf = min(points, key=lambda p: dist_sq(p, query))
    print(f"  Brute-force: {tuple(f'{v:.1f}' for v in bf)}, dist={math.sqrt(dist_sq(bf,query)):.4f}")
    assert dist_sq(nn, query) <= dist_sq(bf, query) + 1e-10, "KD-tree NN mismatch!"
    # KNN
    k = min(5, n)
    knn_res = knn(tree, query, k)
    print(f"\n{k}-NN:")
    for neg_d, p in sorted(knn_res, key=lambda x: -x[0]):
        print(f"  {tuple(f'{v:.1f}' for v in p)}, dist={math.sqrt(-neg_d):.4f}")
    # Range search
    lo = tuple(40 for _ in range(dims)); hi = tuple(60 for _ in range(dims))
    rng = range_search(tree, lo, hi)
    bf_rng = [p for p in points if all(40<=v<=60 for v in p)]
    print(f"\nRange [{lo}..{hi}]: {len(rng)} found (brute-force: {len(bf_rng)})")

if __name__ == "__main__":
    main()
