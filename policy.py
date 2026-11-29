"""Certify local replacement decisions for frozen node classifiers."""
from fractions import Fraction
from math import comb, sqrt
from typing import NamedTuple

import numpy as np
from scipy.stats import hypergeom, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor


def context_scores(p, q, graph, calibration_p, calibration_q, calibration, labels, split):
    """Fit the contextual candidate on held-out training predictions, then freeze it."""
    def features(first, second):
        degree = np.diff(graph.indptr)
        norm = np.maximum(degree, 1)[:, None]
        return np.column_stack((first, second, graph @ first / norm, graph @ second / norm,
                                np.log1p(degree))).astype(np.float32)

    model = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.08, max_leaf_nodes=15,
                min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=31571 + split)
    model.fit(features(calibration_p, calibration_q)[calibration], labels)
    if not np.array_equal(model.classes_, np.arange(p.shape[1])):
        raise ValueError("Calibration labels must cover each class column.")
    return model.predict_proba(features(p, q))


def candidates(p, q, graph, design, design_labels, fused):
    """Build the study's ordered actions from frozen probabilities and a binary CSR graph."""
    incumbent, alternate = p.argmax(1), q.argmax(1)
    changed = incumbent != alternate
    degree = np.diff(graph.indptr)
    denom = np.maximum(degree, 1)
    p_rank, q_rank = (rankdata(v.max(1)) / len(v) for v in (p, q))
    advantage = q_rank - p_rank
    indices = np.flatnonzero(changed)
    order = np.argsort(-advantage[indices], kind="stable")
    top = np.zeros(len(p), dtype=bool)
    top[indices[order[:(len(indices) + 3) // 4]]] = True
    masks = {"all": changed, "rank_advantage": changed & (advantage > 0), "top_quartile": top}

    def neighbor_agreement(labels):
        agreement = np.zeros(len(labels))
        for label in np.unique(labels):
            same = labels == label
            agreement[same] = (graph @ same.astype(np.float32))[same] / denom[same]
        return agreement

    confidence = np.column_stack((p_rank, q_rank, advantage, p.max(1), q.max(1)))
    structure = np.column_stack((confidence, np.log1p(degree), neighbor_agreement(incumbent),
                                 neighbor_agreement(alternate), (graph @ changed.astype(np.float32)) / denom))
    design = np.asarray(design, dtype=np.intp)
    signed = _changes(incumbent[design], alternate[design], design_labels)
    eligible = changed[design]
    for name, features in (("confidence_tree", confidence), ("graph_tree", structure)):
        mask = np.zeros_like(changed)
        if eligible.any():
            tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=16, random_state=473)
            tree.fit(features[design[eligible]], signed[eligible])
            mask = changed & (tree.predict(features) > 0)
        masks[name] = mask

    actions = {name: np.where(mask, alternate, incumbent) for name, mask in masks.items()}
    for weight in (0.25, 0.50, 0.75):
        actions[f"mix_{int(100 * weight)}"] = ((1 - weight) * p + weight * q).argmax(1)
    actions["context_all"] = fused.argmax(1)
    actions["context_disagreements"] = np.where(changed, actions["context_all"], incumbent)
    return actions


def _changes(old, new, labels):
    if np.shape(labels) != old.shape:
        raise ValueError("Supply one label per requested index, in the same order.")
    return (new == labels).astype(int) - (old == labels).astype(int)


def select_candidate(names, gains, switches):
    """Select using design labels alone. The original candidate order breaks ties."""
    scores = [g - sqrt(s) for g, s in zip(gains, switches, strict=True)]
    if len(names) != len(scores):
        raise ValueError("Provide one gain and switch count per candidate.")
    best = max(range(len(names)), key=scores.__getitem__)
    return names[best] if scores[best] > 0 else "retain"


def _remaining(sample, target, successes, level):
    """Minimum number of target successes consistent with the one-sided count test."""
    total = sample + target
    low, high = successes, successes + target
    while successes and low < high:
        mid = (low + high) // 2
        tail = hypergeom.sf(successes - 1, total, mid, sample)
        if abs(tail - float(level)) <= max(1e-14, 1e-8 * float(level)):
            terms = range(max(successes, sample + mid - total), min(mid, sample) + 1)
            mass = sum(comb(mid, j) * comb(total - mid, sample - j) for j in terms)
            exceeds = mass * level.denominator > comb(total, sample) * level.numerator
        else:
            exceeds = tail > float(level)
        if exceeds:
            high = mid
        else:
            low = mid + 1
    return low - successes


def gain_bound(wins, losses, neutral, target_switches, classes, alpha=0.05):
    """Lower bound on the net number of additional correct target predictions."""
    if min(wins, losses, neutral, target_switches) < 0 or classes < 2 or not 0 < alpha < 1:
        raise ValueError("Invalid counts, class count, or error level.")
    level = Fraction(str(alpha))
    sample = wins + losses + neutral
    if classes == 2:
        if neutral:
            raise ValueError("A binary switch cannot be neutral.")
        return 2 * _remaining(sample, target_switches, wins, level) - target_switches
    win_min = _remaining(sample, target_switches, wins, level / 2)
    nonloss_min = _remaining(sample, target_switches, sample - losses, level / 2)
    return win_min + nonloss_min - target_switches


class Decision(NamedTuple):
    proposal: str
    action: str
    raw_bound: int
    queries: int


def _evidence(old, new, labels, ids, target, classes, alpha):
    switched = new[ids] != old[ids]
    signed = _changes(old[ids], new[ids], labels)[switched]
    counts = [int(np.count_nonzero(signed == value)) for value in (1, -1, 0)]
    return gain_bound(*counts, int(np.count_nonzero(new[target] != old[target])), classes, alpha)


def focused_policy(incumbent, actions, design, design_labels, target, priority,
                   cap, get_labels, classes, alpha=0.05):
    """Preselect one action, query a random prefix of its switches, and verify once."""
    if cap < 0:
        raise ValueError("The query cap must be nonnegative.")
    design = np.asarray(design, dtype=np.intp)
    priority = np.asarray(priority, dtype=np.intp)
    if cap < 0:
        raise ValueError("The verification cap must be nonnegative.")
    gains = [_changes(incumbent[design], new[design], design_labels).sum() for new in actions.values()]
    switches = [np.count_nonzero(new[design] != incumbent[design]) for new in actions.values()]
    name = select_candidate(list(actions), gains, switches)
    if name == "retain":
        return Decision(name, name, 0, 0)
    new = actions[name]
    ids = priority[new[priority] != incumbent[priority]][:cap]
    labels = get_labels(ids) if len(ids) else np.empty(0, dtype=int)
    bound = _evidence(incumbent, new, labels, ids, target, classes, alpha)
    return Decision(name, name if bound > 0 else "retain", bound, len(ids))


def family_policy(incumbent, actions, audit, target, get_labels, classes, alpha=0.05):
    """Verify the original five hard regions on a shared, already assigned audit sample."""
    names = ("all", "rank_advantage", "top_quartile", "confidence_tree", "graph_tree")
    ids = np.asarray(audit, dtype=np.intp)
    labels = get_labels(ids) if len(ids) else np.empty(0, dtype=int)
    bounds = {k: _evidence(incumbent, actions[k], labels, ids, target, classes, alpha / len(names))
              for k in names}
    best = max(names, key=bounds.get)
    return Decision(best, best if bounds[best] > 0 else "retain", bounds[best], len(ids))


def group_bound(target_switches, incoming, outgoing, internal, minimum_wins, maximum_losses):
    """Sharp class-group lower endpoint from pooled win/loss limits and switch directions."""
    n = target_switches
    if not (0 <= internal <= min(incoming, outgoing) and incoming + outgoing - internal <= n
            and 0 <= minimum_wins <= n and 0 <= maximum_losses <= n):
        raise ValueError("Switch capacities or pooled count limits are inconsistent.")
    possible_losses = min(outgoing, maximum_losses, n - minimum_wins)
    forced_wins = max(0, minimum_wins - (n - incoming) + max(0, possible_losses - internal))
    return forced_wins - possible_losses


def joint_bound_small(wins, losses, neutral, target_switches, alpha=0.05):
    """Exact joint signed-count inversion by enumeration for small multiclass examples."""
    m = wins + losses + neutral
    r = target_switches
    if min(wins, losses, neutral, r) < 0 or m + r > 50 or not 0 < alpha < 1:
        raise ValueError("Use nonnegative counts, at most 50 pooled switches, and 0 < alpha < 1.")
    level = Fraction(str(alpha))
    denominator = comb(m + r, m)
    for gain in range(-r, r + 1):
        for target_losses in range(max(0, -gain), (r - gain) // 2 + 1):
            w = wins + target_losses + gain
            loss = losses + target_losses
            ties = m + r - w - loss
            mass = 0
            for x in range(max(0, m - loss - ties), min(w, m) + 1):
                for y in range(max(0, m - x - ties), min(loss, m - x, x - wins + losses) + 1):
                    mass += comb(w, x) * comb(loss, y) * comb(ties, m - x - y)
            if mass * level.denominator > denominator * level.numerator:
                return gain
    raise ArithmeticError("No feasible population passed the joint test.")
