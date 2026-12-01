"""Step 9: name each blob (kNN or SVM, Lecture 13).  Step 10: PASS / FAIL against the spec."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# The feature vector: always these numbers, always in this order.
SHAPE = ["length_mm", "width_mm", "area_mm2", "elongation", "solidity", "mean_diff"]
STRENGTH = ["pc_mean", "pc_max", "z_max", "signed", "bright_frac"]   # step 8b (Inspector.add_features)
LOCATION = ["x", "y"]                                               # + one-hot of the component box it is on
FEATURE_SETS = {"shape": SHAPE, "shape+strength": SHAPE + STRENGTH,
                "shape+strength+location": SHAPE + STRENGTH + LOCATION}
FEATURES = SHAPE                                                    # default / backwards compatible

CLASS_ORDER = ["scratch", "crack", "bent", "melt", "missing", "combined", "noise"]

# 'combined' photos hold several defect types and their masks do not say which region is which,
# so they are scored for PASS/FAIL and detection but are not used to teach or score defect names.
NOT_FOR_KNN = {"combined"}


def feature_vector(blob, features="shape"):
    names = FEATURE_SETS[features]
    v = [float(blob[f]) for f in names]
    if features.endswith("location"):
        v += list(blob["region_onehot"])
    return v


def make_knn(k):
    """z-score scaling (fitted on TRAIN only) followed by k-nearest-neighbours."""
    return Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])


def make_classifier(kind="knn", k=5, C=1.0):
    """kind knn: k nearest neighbours vote.  kind svm: support vector machine with an RBF kernel; it learns
    a smooth boundary between the classes instead of copying the nearest examples, and class_weight
    'balanced' stops the many noise blobs from out-voting the rarer defect types."""
    if kind == "svm":
        clf = SVC(C=C, gamma="scale", class_weight="balanced")
    else:
        clf = KNeighborsClassifier(n_neighbors=k)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def class_scores(model, X):
    """One score per class (higher = more likely): kNN vote fractions, or SVM one-vs-rest decision values
    turned into 0..1 with a softmax so they can be shown as a confidence."""
    if hasattr(model, "decision_function") and not hasattr(model[-1], "n_neighbors"):
        s = model.decision_function(X)
        if s.ndim == 1:
            s = np.stack([-s, s], 1)
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return model.predict_proba(X)


class TwoStage:
    """Step 9 in two questions, each with its own classifier:
      1. gate  - is this blob a defect or noise?   (shape + strength: where a blob sits must NOT decide
                 whether it is a defect, or real defects in glare-prone spots would be thrown away)
      2. namer - which defect is it?               (trained on defect blobs only, may also use location:
                 melt sits on pins / solder joints, scratches on the bare board)"""

    def __init__(self, gate, gate_features, namer, namer_features):
        self.gate, self.gate_features = gate, gate_features
        self.namer, self.namer_features = namer, namer_features
        self.classes_ = gate.classes_

    def name_blobs(self, blobs):
        Xg = np.array([feature_vector(b, self.gate_features) for b in blobs])
        pg = class_scores(self.gate, Xg)
        gcls = list(self.gate.classes_)
        nz = gcls.index("noise") if "noise" in gcls else None
        Xn = np.array([feature_vector(b, self.namer_features) for b in blobs])
        pn = class_scores(self.namer, Xn) if self.namer is not None else None
        ncls = list(self.namer.classes_) if self.namer is not None else []
        for b, g, n in zip(blobs, pg, pn if pn is not None else [None] * len(blobs)):
            g = g.copy()
            if b.get("sure") and nz is not None:
                g[nz] = -1
            i = int(np.argmax(g))
            if nz is not None and i == nz:
                b["name"], b["confidence"] = "noise", float(g[i])
            elif n is not None:
                j = int(np.argmax(n))
                b["name"], b["confidence"] = ncls[j], float(n[j])
            else:
                b["name"], b["confidence"] = gcls[i], float(g[i])


def rule_name(blob, allowed):
    """Fallback used only if no classifier could be trained (e.g. no training blobs)."""
    if "missing" in allowed and blob["elongation"] < 3 and blob["area_px"] > 300:
        return "missing"
    if "scratch" in allowed and blob["elongation"] >= 6 and blob["solidity"] >= 0.6:
        return "scratch"
    if "crack" in allowed and blob["elongation"] >= 2 and blob["solidity"] < 0.6:
        return "crack"
    if "missing" in allowed and blob["area_px"] > 300:
        return "missing"
    return "noise"


def name_blobs(blobs, model, allowed, features="shape"):
    """Attach `name` and `confidence` to every blob."""
    if not blobs:
        return
    if model is None:
        for b in blobs:
            b["name"], b["confidence"] = rule_name(b, allowed), 1.0
        return
    if hasattr(model, "name_blobs"):            # TwoStage
        model.name_blobs(blobs)
        return
    X = np.array([feature_vector(b, features) for b in blobs])
    proba = class_scores(model, X)
    classes = list(model.classes_)
    for b, p in zip(blobs, proba):
        if b.get("sure") and "noise" in classes and len(classes) > 1:
            p = p.copy()                     # known to be a defect (on a changed component): best defect type
            p[classes.index("noise")] = -1
        i = int(np.argmax(p))
        b["name"], b["confidence"] = classes[i], float(max(p[i], 0.0))


def decide(defects, spec):
    """Step 10: compare each defect with the written spec. One reject -> FAIL."""
    verdict = "PASS"
    for d in defects:
        limit = float(spec.get(d["name"], 0.0))
        d["result"] = "reject" if d["length_mm"] > limit else "minor"
        if d["result"] == "reject":
            verdict = "FAIL"
    return verdict
