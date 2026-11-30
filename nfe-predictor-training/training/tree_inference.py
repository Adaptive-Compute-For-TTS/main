"""Portable NumPy tree traversal with sklearn's input/threshold precision."""
import numpy as np


def predict_tree(tree, vector):
    value=np.asarray(vector,dtype=np.float32)
    node=0
    while tree['left'][node]!=-1:
        # sklearn casts input to float32 and compares it to a DOUBLE threshold.
        # NumPy 2 weak scalar promotion would round the threshold to float32
        # if the array scalar were compared directly to the Python float.
        feature=float(value[tree['feature'][node]])
        node=tree['left'][node] if feature<=tree['threshold'][node] else tree['right'][node]
    return float(tree['pass_probability'][node])
