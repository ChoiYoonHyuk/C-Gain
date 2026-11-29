# Certified local classifier replacement

`policy.py` contains the experiment's decision rule. Given two frozen classifiers, it selects where to change predictions and uses randomly assigned verification labels to bound the change in the number of correct target predictions. It deploys a change only when the bound is positive.

## Run the examples

Use Python 3.10 or newer. From the extracted folder, run

```sh
python -m pip install numpy scipy scikit-learn
python example.py
```

`example.py` uses the archived counts in `cases.json`. Bounds are recomputed. Realized gains are retrospective observations, in **numbers of correct predictions**.

| Example | What to look for |
| --- | --- |
| Texas, split 2 | The focused policy retains the incumbent (bound −1). A separately evaluated exact joint test gives +2 for the same candidate. Its observed gain was +11. |
| Pokec, split 0 | The focused policy deploys the contextual classifier (bound +1,611). Its observed gain was +1,989. |
| arXiv-Year, split 1 | The bound for classes 0 and 4 is +78. The observed change is +446 for those classes and −191 overall. |

## Apply the policy to frozen predictions

`p` and `q` are node-by-class probability matrices with the same node and class order. `graph` is a symmetric, unweighted CSR adjacency matrix with zero diagonal. Freeze both classifiers before allocating the held-out nodes uniformly at random to disjoint design, verification-reservoir, and target sets. Each index occurs once. Randomly order the reservoir as `priority` and fix the label budget `cap` in advance.

```python
from policy import candidates, focused_policy

actions = candidates(p, q, graph, design, design_labels, fused)
decision = focused_policy(p.argmax(1), actions, design, design_labels, target,
                          priority, cap, get_labels, p.shape[1])
```

`fused` holds frozen contextual probabilities. To fit them, use `context_scores` with two sets of expert predictions made out of fit on the training calibration nodes. Supply the calibration labels in index order. `get_labels(ids)` returns one verification label per requested node in order. The decision exposes the proposed action, deployed action, signed lower bound, and label count.

The default error level is 0.05 per prespecified evaluation. `family_policy` reproduces the five-region comparison with a shared audit sample. `group_bound` converts simultaneous pooled win and loss limits to a bound for a fixed class group. Incoming and outgoing counts both include within-group switches. `joint_bound_small` reproduces the separate joint-inversion analysis for at most 50 pooled switches. Choose the verification rule before observing its labels.
