"""Hand posture tests use 3-D distances, independent of image orientation."""
import numpy as np


def classify(points):
    # Measure extension along each finger, excluding the thumb. A pinch curls
    # the index finger, but the other three fingers usually remain extended.
    p = np.asarray(points, dtype=float)
    fingers = p[5:21].reshape(4, 4, 3)
    mcp, pip, dip, tip = fingers.transpose(1, 0, 2)
    norm = lambda a: np.linalg.norm(a, axis=1)
    arc = norm(mcp-pip) + norm(pip-dip) + norm(dip-tip)
    straight = norm(mcp-tip)/np.maximum(arc, 1e-6)
    reach = norm(tip-p[0])/np.maximum(norm(pip-p[0]), 1e-6)
    bent = (reach < 1.04) & (straight < .87)
    extended = (reach > 1.12) & (straight > .86)
    thumb_out = np.linalg.norm(p[4]-p[0]) > 1.32*np.linalg.norm(p[9]-p[0]) and np.linalg.norm(p[4]-p[5]) > .55*np.linalg.norm(p[9]-p[0])
    if not thumb_out and bent.sum() >= 3 and not extended.any() and reach.mean() < .99:
        return 'fist'
    if extended.all():
        return 'open'
    if bent[1:].sum() >= 2:
        return 'curl'
    return 'other'
