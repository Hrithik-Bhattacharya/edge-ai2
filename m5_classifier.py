import argparse
import csv
from pathlib import Path
from collections import Counter

import numpy as np
from team_audio import clip_list


TEAM = 22

ROOT = Path("mission5_runs")
OUT = ROOT / "task4"

SPLIT_PATH = ROOT / "task3" / "clip_split.csv"

SETTINGS = {
    "Baseline": ROOT / "task2" / "decomposition.npz",
    "A": ROOT / "task3" / "A" / "comparison.npz",
    "B": ROOT / "task3" / "B" / "comparison.npz",
    "C": ROOT / "task3" / "C" / "comparison.npz"
}

MELS = 40
VECTOR_SIZE = 80


def write_csv(path, header, rows):

    with path.open("x", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_npz(path, **arrays):

    with path.open("xb") as f:

        np.savez_compressed(f, **arrays)


def load_split():

    clips = list(clip_list(TEAM))

    expected = {
        str(int(cid)): str(label)
        for cid, label in clips
    }

    assert len(expected) == 144

    with SPLIT_PATH.open(newline="") as f:

        rows = list(csv.DictReader(f))

    assert len(rows) == 144

    manifest = {}

    for row in rows:

        cid = str(int(row["clip_id"]))
        label = row["label"]
        split = row["split"]

        assert cid not in manifest
        assert cid in expected
        assert label == expected[cid]
        assert split in ("train", "test")

        manifest[cid] = (label, split)

    assert set(manifest) == set(expected)

    ids = sorted(manifest, key=int)

    labels = np.array([
        manifest[cid][0]
        for cid in ids
    ])

    splits = np.array([
        manifest[cid][1]
        for cid in ids
    ])

    ids = np.array(ids)

    classes = np.array(
        sorted(set(labels))
    )

    assert len(classes) == 6

    train = splits == "train"
    test = splits == "test"

    assert train.sum() == 96
    assert test.sum() == 48
    assert not np.any(train & test)

    for label in classes:

        assert np.sum(
            train & (labels == label)
        ) == 16

        assert np.sum(
            test & (labels == label)
        ) == 8

    print("\n--- Frozen Split ---")

    print("Total clips:", len(ids))
    print("Training clips:", train.sum())
    print("Testing clips:", test.sum())
    print("Classes:", classes.tolist())
    print("Split verification: PASS")

    return {
        "ids": ids,
        "labels": labels,
        "train": train,
        "test": test,
        "classes": classes,
        "clips": clips
    }


def load_setting(name, path, split):

    print(f"\n--- Loading {name} ---")

    with np.load(path, allow_pickle=False) as data:

        F = data["F"].astype(np.float64)
        B = data["B"].astype(np.float64)

        starts = data["first_sample"]
        labelled_starts = data["labelled_starts"]

        labels = data["labels"].astype(str)

        clip_ids = np.array([
            str(int(cid))
            for cid in data["clip_ids"]
        ])

        fs = int(data["fs"].item())
        win = int(data["win"].item())
        hop = int(data["hop"].item())

    expected_fs = 8000 if name == "C" else 16000

    assert fs == expected_fs
    assert win == fs * 30 // 1000
    assert hop == fs * 20 // 1000

    assert F.shape == (7199, MELS)
    assert B.shape == F.shape

    assert np.isfinite(F).all()
    assert np.isfinite(B).all()

    assert np.issubdtype(
        starts.dtype, np.integer
    )

    assert np.issubdtype(
        labelled_starts.dtype, np.integer
    )

    expected_starts = np.arange(
        0,
        144 * fs - win + 1,
        hop,
        dtype=np.int64
    )

    assert np.array_equal(
        starts,
        expected_starts
    )

    assert len(labelled_starts) == 7056
    assert len(labels) == 7056
    assert len(clip_ids) == 7056

    # Exclude windows crossing clip boundaries.

    owners = starts // fs

    keep = (
        owners ==
        (starts + win - 1) // fs
    )

    assert keep.sum() == 7056

    assert np.array_equal(
        labelled_starts,
        starts[keep]
    )

    expected_ids = np.array([
        str(int(cid))
        for cid, _ in split["clips"]
    ])[owners[keep]]

    expected_labels = np.array([
        str(label)
        for _, label in split["clips"]
    ])[owners[keep]]

    assert np.array_equal(
        clip_ids,
        expected_ids
    )

    assert np.array_equal(
        labels,
        expected_labels
    )

    indices = labelled_starts // hop

    assert np.array_equal(
        starts[indices],
        labelled_starts
    )

    laptop = F[indices]
    board = B[indices]

    assert laptop.shape == (7056, 40)
    assert board.shape == (7056, 40)

    assert len(Counter(clip_ids)) == 144

    assert set(
        Counter(clip_ids).values()
    ) == {49}

    assert set(
        Counter(labels).values()
    ) == {1176}

    print("Sample rate:", fs)
    print("Window:", win)
    print("Hop:", hop)
    print("Full feature shape:", F.shape)
    print("Labelled feature shape:", laptop.shape)
    print("Boundary windows excluded:", 143)
    print("Alignment verification: PASS")

    return {
        "laptop": laptop,
        "board": board,
        "clip_ids": clip_ids,
        "labels": labels,
        "fs": fs,
        "win": win,
        "hop": hop
    }


def aggregate_clips(data, split):

    laptop_vectors = []
    board_vectors = []

    for cid, label in zip(
        split["ids"],
        split["labels"]
    ):

        mask = data["clip_ids"] == cid

        assert mask.sum() == 49

        assert np.all(
            data["labels"][mask] == label
        )

        laptop = data["laptop"][mask]
        board = data["board"][mask]

        # 40 means + 40 standard deviations.

        laptop_vector = np.concatenate([
            laptop.mean(axis=0),
            laptop.std(axis=0, ddof=0)
        ])

        board_vector = np.concatenate([
            board.mean(axis=0),
            board.std(axis=0, ddof=0)
        ])

        laptop_vectors.append(laptop_vector)
        board_vectors.append(board_vector)

    L = np.asarray(
        laptop_vectors,
        dtype=np.float64
    )

    B = np.asarray(
        board_vectors,
        dtype=np.float64
    )

    assert L.shape == (144, VECTOR_SIZE)
    assert B.shape == (144, VECTOR_SIZE)

    assert np.isfinite(L).all()
    assert np.isfinite(B).all()

    print("Laptop clip vectors:", L.shape)
    print("Board clip vectors:", B.shape)
    print("Clip aggregation: PASS")

    return L, B


def preflight(split):

    prepared = {}

    for name, path in SETTINGS.items():

        data = load_setting(
            name,
            path,
            split
        )

        L, B = aggregate_clips(
            data,
            split
        )

        assert L[split["train"]].shape == (
            96, 80
        )

        assert L[split["test"]].shape == (
            48, 80
        )

        assert B[split["test"]].shape == (
            48, 80
        )

        prepared[name] = (L, B)

        print(f"{name} preflight: PASS")

    print("\nALL SETTINGS PREFLIGHT: PASS")

    return prepared


def fit_classifier(L, split):

    train = split["train"]

    X_train = L[train]

    y_train = split["labels"][train]

    classes = split["classes"]

    assert X_train.shape == (96, 80)

    # Standardisation fitted exclusively
    # on laptop training vectors.

    mean = X_train.mean(axis=0)

    std = X_train.std(
        axis=0,
        ddof=0
    )

    active = std > 0

    assert np.any(active)

    safe_std = std.copy()

    safe_std[~active] = 1.0

    def transform(X):

        Z = (X - mean) / safe_std

        # Exclude zero-variance dimensions.

        Z[:, ~active] = 0.0

        assert np.isfinite(Z).all()

        return Z

    Z_train = transform(X_train)

    centroids = []

    for label in classes:

        class_vectors = Z_train[
            y_train == label
        ]

        assert class_vectors.shape == (
            16, 80
        )

        centroid = class_vectors.mean(
            axis=0
        )

        centroids.append(centroid)

    centroids = np.asarray(centroids)

    assert centroids.shape == (6, 80)
    assert np.isfinite(centroids).all()

    print(
        "Zero-variance dimensions:",
        int((~active).sum())
    )

    print("Centroid shape:", centroids.shape)

    return {
        "mean": mean,
        "std": std,
        "safe_std": safe_std,
        "active": active,
        "centroids": centroids,
        "classes": classes,
        "transform": transform
    }


def predict(X, model):

    Z = model["transform"](X)

    # Squared Euclidean distance from
    # every clip to every class centroid.

    distances = np.sum(
        (
            Z[:, None, :] -
            model["centroids"][None, :, :]
        ) ** 2,
        axis=2
    )

    assert distances.shape == (
        len(X), 6
    )

    assert np.isfinite(distances).all()

    # np.argmin uses the first class in
    # the fixed class order when tied.

    indices = np.argmin(
        distances,
        axis=1
    )

    predictions = model["classes"][indices]

    return predictions, distances


def confusion_matrix(y_true, y_pred, classes):

    matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64
    )

    lookup = {
        label: i
        for i, label in enumerate(classes)
    }

    for actual, predicted in zip(
        y_true,
        y_pred
    ):

        matrix[
            lookup[actual],
            lookup[predicted]
        ] += 1

    assert matrix.shape == (6, 6)
    assert matrix.sum() == 48

    assert np.all(
        matrix.sum(axis=1) == 8
    )

    return matrix


def plot_confusion(matrix, classes, title, path):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    im = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=8
    )

    ax.set_xticks(
        np.arange(len(classes))
    )

    ax.set_yticks(
        np.arange(len(classes))
    )

    ax.set_xticklabels(
        classes,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(classes)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for i in range(len(classes)):

        for j in range(len(classes)):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > 4
                    else "black"
                )
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Number of clips"
    )

    fig.tight_layout()

    with path.open("xb") as f:

        fig.savefig(
            f,
            format="png",
            dpi=160
        )

    plt.close(fig)


def evaluate(name, L, B, split):

    print(f"\n--- Evaluating {name} ---")

    test = split["test"]

    ids = split["ids"][test]

    y_true = split["labels"][test]

    classes = split["classes"]

    # Train only on laptop training data.

    model = fit_classifier(L, split)

    # Same model, same held-out clip IDs.

    laptop_pred, laptop_distances = predict(
        L[test],
        model
    )

    board_pred, board_distances = predict(
        B[test],
        model
    )

    assert len(laptop_pred) == 48
    assert len(board_pred) == 48

    laptop_correct = laptop_pred == y_true

    board_correct = board_pred == y_true

    laptop_count = int(
        laptop_correct.sum()
    )

    board_count = int(
        board_correct.sum()
    )

    laptop_accuracy = (
        100 * laptop_count / 48
    )

    board_accuracy = (
        100 * board_count / 48
    )

    delta = (
        board_accuracy - laptop_accuracy
    )

    unchanged = int(np.sum(
        laptop_pred == board_pred
    ))

    changed = int(np.sum(
        laptop_pred != board_pred
    ))

    correct_to_wrong = int(np.sum(
        laptop_correct & ~board_correct
    ))

    wrong_to_correct = int(np.sum(
        ~laptop_correct & board_correct
    ))

    both_correct = int(np.sum(
        laptop_correct & board_correct
    ))

    both_wrong = int(np.sum(
        ~laptop_correct & ~board_correct
    ))

    assert unchanged + changed == 48

    assert (
        both_correct
        + both_wrong
        + correct_to_wrong
        + wrong_to_correct
    ) == 48

    assert (
        board_count - laptop_count
    ) == (
        wrong_to_correct - correct_to_wrong
    )

    assert np.isclose(
        delta,
        100 * (
            wrong_to_correct
            - correct_to_wrong
        ) / 48
    )

    laptop_cm = confusion_matrix(
        y_true,
        laptop_pred,
        classes
    )

    board_cm = confusion_matrix(
        y_true,
        board_pred,
        classes
    )

    assert np.trace(
        laptop_cm
    ) == laptop_count

    assert np.trace(
        board_cm
    ) == board_count

    out = OUT / name

    out.mkdir(exist_ok=False)

    # Save paired predictions.

    write_csv(
        out / "predictions.csv",
        [
            "clip_id",
            "true_label",
            "laptop_prediction",
            "board_prediction",
            "laptop_correct",
            "board_correct",
            "prediction_changed"
        ],
        [
            (
                cid,
                actual,
                lp,
                bp,
                int(lc),
                int(bc),
                int(lp != bp)
            )
            for cid, actual, lp, bp, lc, bc
            in zip(
                ids,
                y_true,
                laptop_pred,
                board_pred,
                laptop_correct,
                board_correct
            )
        ]
    )

    # Per-class accuracy.

    class_rows = []

    for label in classes:

        mask = y_true == label

        assert mask.sum() == 8

        lc = int(
            laptop_correct[mask].sum()
        )

        bc = int(
            board_correct[mask].sum()
        )

        class_rows.append([
            label,
            8,
            lc,
            bc,
            100 * lc / 8,
            100 * bc / 8,
            100 * (bc - lc) / 8
        ])

    write_csv(
        out / "per_class_accuracy.csv",
        [
            "class",
            "test_clips",
            "laptop_correct",
            "board_correct",
            "laptop_accuracy_pct",
            "board_accuracy_pct",
            "board_minus_laptop_pp"
        ],
        class_rows
    )

    # Save both confusion matrices.

    for side, matrix in (
        ("laptop", laptop_cm),
        ("board", board_cm)
    ):

        write_csv(
            out / f"{side}_confusion.csv",
            ["true/predicted"] + classes.tolist(),
            [
                [label] + matrix[i].tolist()
                for i, label in enumerate(classes)
            ]
        )

        plot_confusion(
            matrix,
            classes,
            f"{name}: {side} confusion matrix",
            out / f"{side}_confusion.png"
        )

    # Preserve fitted model and exact
    # clip-level features for verification.

    save_npz(
        out / "classifier.npz",
        clip_ids=split["ids"],
        labels=split["labels"],
        train_mask=split["train"],
        test_mask=split["test"],
        laptop_vectors=L,
        board_vectors=B,
        classes=classes,
        training_mean=model["mean"],
        training_std=model["std"],
        active_dimensions=model["active"],
        centroids=model["centroids"],
        test_clip_ids=ids,
        y_true=y_true,
        laptop_predictions=laptop_pred,
        board_predictions=board_pred,
        laptop_distances=laptop_distances,
        board_distances=board_distances,
        laptop_confusion=laptop_cm,
        board_confusion=board_cm
    )

    result = {
        "setting": name,
        "test_clips": 48,
        "laptop_correct": laptop_count,
        "board_correct": board_count,
        "laptop_accuracy_pct": laptop_accuracy,
        "board_accuracy_pct": board_accuracy,
        "board_minus_laptop_pp": delta,
        "unchanged_predictions": unchanged,
        "changed_predictions": changed,
        "laptop_correct_to_board_wrong":
            correct_to_wrong,
        "laptop_wrong_to_board_correct":
            wrong_to_correct,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "zero_variance_dimensions":
            int((~model["active"]).sum())
    }

    write_csv(
        out / "summary.csv",
        list(result.keys()),
        [list(result.values())]
    )

    print(
        f"Laptop accuracy: "
        f"{laptop_count}/48 "
        f"({laptop_accuracy:.4f}%)"
    )

    print(
        f"Board accuracy: "
        f"{board_count}/48 "
        f"({board_accuracy:.4f}%)"
    )

    print(
        f"Board minus laptop: "
        f"{delta:+.4f} percentage points"
    )

    print("Unchanged predictions:", unchanged)
    print("Changed predictions:", changed)

    print(
        "Laptop correct -> board wrong:",
        correct_to_wrong
    )

    print(
        "Laptop wrong -> board correct:",
        wrong_to_correct
    )

    print("Both correct:", both_correct)
    print("Both wrong:", both_wrong)

    print("\nPer-class accuracy:")

    for row in class_rows:

        label, _, lc, bc, la, ba, change = row

        print(
            f"{label}: "
            f"laptop={lc}/8 ({la:.2f}%), "
            f"board={bc}/8 ({ba:.2f}%), "
            f"delta={change:+.2f} pp"
        )

    print(f"{name} evaluation: PASS")

    return result


def plot_accuracy(results):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    names = [
        r["setting"]
        for r in results
    ]

    laptop = [
        r["laptop_accuracy_pct"]
        for r in results
    ]

    board = [
        r["board_accuracy_pct"]
        for r in results
    ]

    x = np.arange(len(names))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars1 = ax.bar(
        x - width / 2,
        laptop,
        width,
        label="Laptop"
    )

    bars2 = ax.bar(
        x + width / 2,
        board,
        width,
        label="Board"
    )

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)

    ax.set_ylim(0, 110)

    ax.set_ylabel("Test accuracy (%)")

    ax.set_title(
        "Nearest-centroid classification: "
        "Laptop vs Board"
    )

    ax.legend()

    fig.tight_layout()

    with (OUT / "accuracy_comparison.png").open(
        "xb"
    ) as f:

        fig.savefig(
            f,
            format="png",
            dpi=160
        )

    plt.close(fig)


def save_summary(results):

    write_csv(
        OUT / "summary.csv",
        list(results[0].keys()),
        [
            list(result.values())
            for result in results
        ]
    )

    plot_accuracy(results)

    print("\n--- FINAL CLASSIFIER COMPARISON ---")

    print(
        f"{'Setting':<12}"
        f"{'Laptop':>12}"
        f"{'Board':>12}"
        f"{'Delta (pp)':>14}"
        f"{'Changed':>10}"
    )

    for r in results:

        print(
            f"{r['setting']:<12}"
            f"{r['laptop_accuracy_pct']:>11.2f}%"
            f"{r['board_accuracy_pct']:>11.2f}%"
            f"{r['board_minus_laptop_pp']:>+14.2f}"
            f"{r['changed_predictions']:>10}"
        )

    print("\nResults saved:", OUT)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    args = parser.parse_args()

    split = load_split()

    prepared = preflight(split)

    if args.preflight:

        return 0

    # Never overwrite previous evidence.

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    results = []

    for name, (L, B) in prepared.items():

        result = evaluate(
            name,
            L,
            B,
            split
        )

        results.append(result)

    save_summary(results)

    print("\nCLASSIFICATION COMPLETED")
    print("OVERALL RESULT: PASS")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())