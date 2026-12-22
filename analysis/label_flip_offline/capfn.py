import numpy as np

def proportional_cap(v, cap):
    """Cap the largest weights and share what is cut off among the others in proportion to their weight."""
    w = v / v.sum()
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        w[over] = cap
        free = ~(w >= cap - 1e-12)
        if w[free].sum() <= 0:
            break
        w[free] *= (1 - (~free).sum() * cap) / w[free].sum()
    return w
