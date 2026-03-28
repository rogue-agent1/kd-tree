#!/usr/bin/env python3
"""kd_tree - K-dimensional tree for nearest neighbor search."""
import sys,math,json
class KDNode:
    def __init__(s,point,left=None,right=None,axis=0):s.point=point;s.left=left;s.right=right;s.axis=axis
def build(points,depth=0):
    if not points:return None
    k=len(points[0]);axis=depth%k;points.sort(key=lambda p:p[axis]);mid=len(points)//2
    return KDNode(points[mid],build(points[:mid],depth+1),build(points[mid+1:],depth+1),axis)
def dist(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def nearest(root,target,best=None,best_d=float('inf')):
    if not root:return best,best_d
    d=dist(root.point,target)
    if d<best_d:best,best_d=root.point,d
    axis=root.axis;diff=target[axis]-root.point[axis]
    near=root.left if diff<0 else root.right;far=root.right if diff<0 else root.left
    best,best_d=nearest(near,target,best,best_d)
    if abs(diff)<best_d:best,best_d=nearest(far,target,best,best_d)
    return best,best_d
def range_search(root,lo,hi,results=None):
    if results is None:results=[]
    if not root:return results
    if all(l<=p<=h for p,l,h in zip(root.point,lo,hi)):results.append(root.point)
    axis=root.axis
    if lo[axis]<=root.point[axis]:range_search(root.left,lo,hi,results)
    if hi[axis]>=root.point[axis]:range_search(root.right,lo,hi,results)
    return results
if __name__=="__main__":
    points=[(2,3),(5,4),(9,6),(4,7),(8,1),(7,2),(1,8),(3,5),(6,9)]
    tree=build([list(p) for p in points]);print(f"Points: {points}")
    q=[5,5];nn,d=nearest(tree,q);print(f"Nearest to {q}: {nn} (dist={d:.2f})")
    lo,hi=[3,2],[7,6];r=range_search(tree,lo,hi);print(f"Range [{lo},{hi}]: {r}")
