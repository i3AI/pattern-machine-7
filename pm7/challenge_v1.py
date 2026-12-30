"""Test whether a candidate forecast beats equally trained past copies."""
import numpy as np

def challenge(errors,baseline):
    scores=np.array(errors)
    absolute=bool(scores[0]<=.98*baseline)
    return absolute, bool(absolute and scores[0]<scores[1:].min())
