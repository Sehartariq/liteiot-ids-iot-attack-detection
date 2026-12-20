"""The full experiment, one function per step. main.py calls these."""
import json
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config
from .data import clean_features, feature_columns, load_sample
from .evaluate import full_report, scores
from .features import Preprocessor, rank_features
from .labels import target_for_level
from .student import TorchClassifier
from .teacher import teacher_logits, train_teacher


@dataclass
class LevelData:
    level: int
    encoder: LabelEncoder
    all_features: list
    features: list
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def prepare_level(level, n_features=config.N_FEATURES, seed=config.SEED) -> LevelData:
    """Load the sample, make the label column for this level, split 70/15/15, pick features."""
    df = load_sample()
    feats = feature_columns(df)
    X = clean_features(df[feats])
    enc = LabelEncoder()
    y = enc.fit_transform(target_for_level(df["label"], level))

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE), stratify=y_tmp,
        random_state=seed)

    imp_file = config.RESULT_DIR / f"feature_importance_level{level}.csv"
    if imp_file.exists():
        imp = pd.read_csv(imp_file, index_col=0)["importance"]
    else:
        print(f"  ranking {len(feats)} features...")
        imp = rank_features(X_train, y_train, seed)
        imp.to_csv(imp_file)
    chosen = [f for f in imp.index if f in feats][:n_features]
    return LevelData(level, enc, feats, chosen, X_train, X_val, X_test, y_train, y_val, y_test)


def _save_confusion(y_true, y_pred, class_names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)), normalize="true")
    size = max(5, len(class_names) * 0.35)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    if len(class_names) <= 10:
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_importance(level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = pd.read_csv(config.RESULT_DIR / f"feature_importance_level{level}.csv", index_col=0)["importance"]
    top = imp.head(config.N_FEATURES)[::-1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(top.index, top.values, color="#3b6ea8")
    ax.set_xlabel("Share of total gain")
    ax.set_title(f"Top {len(top)} features ({level} classes)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"feature_importance_level{level}.png", dpi=150)
    plt.close(fig)


def train_teacher_student(level, quick=False, verbose=True):
    """Train teacher + student for one level, evaluate on the test set, export for router."""
    from .export import quantize_student, quantized_predict, quantized_size_kb, write_router_files

    config.make_dirs()
    t0 = time.time()
    d = prepare_level(level)
    print(f"\n=== Level {level}: {len(d.encoder.classes_)} classes, "
          f"{len(d.X_train):,} train / {len(d.X_val):,} val / {len(d.X_test):,} test rows ===")
    print(f"  using {len(d.features)} features: {', '.join(d.features)}")
    pre = Preprocessor(d.features).fit(d.X_train)
    Xtr, Xva, Xte = pre.transform(d.X_train), pre.transform(d.X_val), pre.transform(d.X_test)

    print("  training teacher (LightGBM)...")
    teacher = train_teacher(Xtr, d.y_train, Xva, d.y_val, n_estimators=80 if quick else 400)
    t_logits = teacher_logits(teacher, Xtr)

    print("  training student (tiny network) with distillation...")
    student = TorchClassifier(epochs=8 if quick else config.EPOCHS, verbose=verbose)
    student.fit(Xtr, d.y_train, teacher_logits=t_logits, X_val=Xva, y_val=d.y_val)

    layers = quantize_student(student)
    q_pred = quantized_predict(layers, Xte)

    rows = [full_report("Teacher (LightGBM)", teacher, Xte, d.y_test),
            full_report("LiteIoT student (float32)", student, Xte, d.y_test)]
    q_row = {"model": "LiteIoT student (int8, router)", **scores(d.y_test, q_pred),
             "size_kb": quantized_size_kb(layers, len(d.features)),
             "latency_ms": rows[1]["latency_ms"]}
    rows.append(q_row)
    res = pd.DataFrame(rows)
    res.insert(1, "level", level)
    res["params"] = [np.nan, student.n_params(), student.n_params()]
    res.to_csv(config.RESULT_DIR / f"teacher_student_level{level}.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    names = [str(c) for c in d.encoder.classes_]
    s_pred = student.predict(Xte)
    report = classification_report(d.y_test, s_pred, labels=range(len(names)),
                                   target_names=names, digits=4, zero_division=0)
    (config.RESULT_DIR / f"student_per_class_level{level}.txt").write_text(report)
    _save_confusion(d.y_test, s_pred, names, config.FIG_DIR / f"confusion_student_level{level}.png",
                    f"LiteIoT student, {level} classes")
    _save_importance(level)

    joblib.dump({"teacher": teacher, "preprocessor": pre, "encoder": d.encoder},
                config.MODEL_DIR / f"teacher_level{level}.joblib")
    import torch
    torch.save({"state_dict": student.model.state_dict(), "features": d.features,
                "classes": names, "hidden": config.STUDENT_HIDDEN},
               config.MODEL_DIR / f"student_level{level}.pt")
    write_router_files(layers, pre, names, config.EXPORT_DIR / f"level{level}", level)
    print(f"  done in {time.time() - t0:.0f}s. Router files in {config.EXPORT_DIR / f'level{level}'}")
    return res


def run_baselines(level, quick=False, skip=()):
    """Train the 9 comparison models on the same features and split, report on test."""
    from .baselines import make_baselines

    config.make_dirs()
    d = prepare_level(level)
    pre = Preprocessor(d.features).fit(d.X_train)
    Xtr, Xte = pre.transform(d.X_train), pre.transform(d.X_test)
    n_classes = len(d.encoder.classes_)
    rows = []
    for name, model in make_baselines(n_classes, quick=quick).items():
        if name in skip:
            continue
        print(f"  [{level} classes] {name}...", flush=True)
        t0 = time.time()
        model.fit(Xtr, d.y_train)
        row = full_report(name, model, Xte, d.y_test)
        row["train_s"] = time.time() - t0
        rows.append(row)
        print(f"      macro-F1 {row['macro_f1']:.4f}  size {row['size_kb']:.1f} KB  "
              f"{row['latency_ms']:.3f} ms/row")
    res = pd.DataFrame(rows)
    res.insert(1, "level", level)
    res.to_csv(config.RESULT_DIR / f"baselines_level{level}.csv", index=False)
    return res


def _student_variant(alpha=config.KD_ALPHA, class_balanced=True, epochs=config.EPOCHS):
    return TorchClassifier(alpha=alpha, class_balanced=class_balanced, epochs=epochs)


def cross_validate(level, folds=config.CV_FOLDS, quick=False, models=None):
    """k-fold CV on train+val data, then Wilcoxon tests: is the student different from each model?"""
    from scipy.stats import wilcoxon

    from .baselines import make_baselines

    config.make_dirs()
    d = prepare_level(level)
    X = pd.concat([d.X_train, d.X_val])
    y = np.concatenate([d.y_train, d.y_val])
    n_classes = len(d.encoder.classes_)
    models = models or ["LiteIoT student", "LightGBM", "Random Forest", "Decision Tree", "MLP"]
    epochs = 8 if quick else config.EPOCHS

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.SEED)
    rows = []
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        pre = Preprocessor(d.features).fit(X.iloc[tr])
        Xtr, Xte = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
        base = make_baselines(n_classes, quick=quick)
        for name in models:
            if name == "LiteIoT student":
                teacher = train_teacher(Xtr, y[tr], n_estimators=80 if quick else 300)
                m = _student_variant(epochs=epochs)
                m.fit(Xtr, y[tr], teacher_logits=teacher_logits(teacher, Xtr))
            else:
                m = base[name]
                m.fit(Xtr, y[tr])
            s = scores(y[te], np.asarray(m.predict(Xte)).ravel())
            rows.append({"fold": k, "model": name, **s})
            print(f"  [{level} classes] fold {k}/{folds} {name}: macro-F1 {s['macro_f1']:.4f}", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(config.RESULT_DIR / f"cv_folds_level{level}.csv", index=False)

    summary = cv.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    ref = cv[cv.model == "LiteIoT student"].sort_values("fold")["macro_f1"].to_numpy()
    pvals = {}
    for name in models:
        if name == "LiteIoT student":
            continue
        other = cv[cv.model == name].sort_values("fold")["macro_f1"].to_numpy()
        diff = ref - other
        pvals[name] = np.nan if np.allclose(diff, 0) else wilcoxon(ref, other).pvalue
    summary["wilcoxon_p_vs_student"] = pd.Series(pvals)
    summary.to_csv(config.RESULT_DIR / f"cv_summary_level{level}.csv")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    return summary


def ablation(level, quick=False):
    """Remove one part of the method at a time to show each part helps."""
    config.make_dirs()
    d = prepare_level(level)
    epochs = 8 if quick else config.EPOCHS
    trees = 80 if quick else 400

    def run(features, alpha, cb):
        pre = Preprocessor(features).fit(d.X_train)
        Xtr, Xva, Xte = pre.transform(d.X_train), pre.transform(d.X_val), pre.transform(d.X_test)
        logits = None
        if alpha > 0:
            t = train_teacher(Xtr, d.y_train, Xva, d.y_val, n_estimators=trees)
            logits = teacher_logits(t, Xtr)
        m = _student_variant(alpha=alpha, class_balanced=cb, epochs=epochs)
        m.fit(Xtr, d.y_train, teacher_logits=logits, X_val=Xva, y_val=d.y_val)
        return {**scores(d.y_test, m.predict(Xte)), "params": m.n_params()}

    variants = {
        "Full LiteIoT (feature selection + distillation + rare-class weights)": (d.features, config.KD_ALPHA, True),
        "No distillation (labels only)": (d.features, 0.0, True),
        "No rare-class weights": (d.features, config.KD_ALPHA, False),
        "No distillation, no rare-class weights (plain tiny network)": (d.features, 0.0, False),
        f"All {len(d.all_features)} features (no feature selection)": (d.all_features, config.KD_ALPHA, True),
    }
    rows = []
    for name, (f, a, cb) in variants.items():
        print(f"  [{level} classes] ablation: {name}...", flush=True)
        rows.append({"variant": name, **run(f, a, cb)})
    res = pd.DataFrame(rows)
    res.insert(1, "level", level)
    res.to_csv(config.RESULT_DIR / f"ablation_level{level}.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return res


def load_trained(level):
    """Load the saved student, teacher and preprocessing for a level (no training)."""
    import torch

    from .student import TinyMLP

    tpath = config.MODEL_DIR / f"teacher_level{level}.joblib"
    spath = config.MODEL_DIR / f"student_level{level}.pt"
    if not (tpath.exists() and spath.exists()):
        raise FileNotFoundError(f"No saved models for level {level} in {config.MODEL_DIR}. "
                                "Run:  python main.py train")
    saved = joblib.load(tpath)
    ck = torch.load(spath, weights_only=False)
    clf = TorchClassifier(hidden=tuple(ck["hidden"]))
    clf.model = TinyMLP(len(ck["features"]), len(ck["classes"]), tuple(ck["hidden"]))
    clf.model.load_state_dict(ck["state_dict"])
    return clf, saved["teacher"], saved["preprocessor"], saved["encoder"]


def demo(level, csv=None, n_rows=None):
    """Use the saved models without training.

    With no csv: score the saved student and teacher on the test split of data/sample.parquet.
    With a csv:  label every row of that file (any CICIoT2023 CSV) and, if it has a Label
                 column, say how many the student got right.
    """
    from .data import clean_features
    from .labels import target_for_level

    student, teacher, pre, enc = load_trained(level)
    names = [str(c) for c in enc.classes_]
    if csv is None:
        d = prepare_level(level)
        X, y_true = d.X_test, d.y_test
        print(f"Level {level}: checking saved models on {len(X):,} test rows (no training)...")
    else:
        df = pd.read_csv(csv, nrows=n_rows, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        label_col = next((c for c in ("label", "Label", "LABEL") if c in df.columns), None)
        missing = [f for f in pre.features if f not in df.columns]
        if missing:
            raise ValueError(f"{csv} is missing columns the model needs: {missing}")
        X = clean_features(df[pre.features])
        y_true = None
        if label_col:
            truth = target_for_level(df[label_col], level)
            known = truth.isin(enc.classes_)
            X, truth = X[known.values], truth[known]
            y_true = enc.transform(truth)
        print(f"Level {level}: labelling {len(X):,} rows from {csv} (no training)...")

    Xs = pre.transform(X)
    pred = student.predict(Xs)
    counts = pd.Series([names[i] for i in pred]).value_counts()
    print("\nStudent's answers (rows per class):")
    print(counts.to_string())
    if y_true is not None:
        s = scores(y_true, pred)
        t = scores(y_true, np.asarray(teacher.predict(Xs)).ravel())
        print(f"\nStudent: accuracy {s['accuracy']:.4f}, macro F1 {s['macro_f1']:.4f}  "
              f"({student.n_params():,} parameters)")
        print(f"Teacher: accuracy {t['accuracy']:.4f}, macro F1 {t['macro_f1']:.4f}")
    return pred


def summary_table():
    """Combine all result CSVs into one Markdown file for the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ["# LiteIoT IDS results", ""]
    for level in config.LEVELS:
        parts = []
        for f in (f"teacher_student_level{level}.csv", f"baselines_level{level}.csv"):
            p = config.RESULT_DIR / f
            if p.exists():
                parts.append(pd.read_csv(p))
        if not parts:
            continue
        t = pd.concat(parts, ignore_index=True)
        t = t[["model", "accuracy", "macro_f1", "size_kb", "latency_ms"]].sort_values("macro_f1", ascending=False)
        out += [f"## {level} classes (test set)", "", t.to_markdown(index=False, floatfmt=".4f"), ""]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for k, (_, r) in enumerate(t.iterrows()):
            star = "LiteIoT" in r["model"]
            ax.scatter(r["size_kb"], r["macro_f1"], s=80 if star else 40,
                       color="#d62728" if star else "#3b6ea8", zorder=3)
            ax.annotate(r["model"], (r["size_kb"], r["macro_f1"]), fontsize=7,
                        xytext=(5, 4 if k % 2 == 0 else -10), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("Model size (KB, log scale)")
        ax.set_ylabel("Macro F1")
        ax.set_title(f"Size vs. macro F1, {level} classes")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(config.FIG_DIR / f"size_vs_f1_level{level}.png", dpi=150)
        plt.close(fig)

        for name, title in (("ablation", "Ablation"), ("cv_summary", f"{config.CV_FOLDS}-fold cross-validation")):
            p = config.RESULT_DIR / f"{name}_level{level}.csv"
            if p.exists():
                out += [f"### {title}, {level} classes", "",
                        pd.read_csv(p).to_markdown(index=False, floatfmt=".4f"), ""]
    path = config.RESULT_DIR / "RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {path}")
    return path
