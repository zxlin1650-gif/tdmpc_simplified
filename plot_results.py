import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def main():
    run_dir = Path("runs/seed0")

    train = read_csv(run_dir / "train.csv")
    evaluations = read_csv(run_dir / "eval.csv")
    best_test = read_csv(
        run_dir / "best_test_seed20000_n10.csv"
    )
    last_test = read_csv(
        run_dir / "last_test_seed20000_n10.csv"
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    # 四种训练指标。
    for ax, name, title in zip(
        axes.flat[:4],
        ["loss", "consistency", "reward", "q"],
        [
            "Total training loss",
            "Latent consistency loss",
            "Reward prediction loss",
            "Q loss",
        ],
    ):
        ax.plot(column(train, "step"), column(train, name))
        ax.set_title(title)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)

    # 训练期间的模型选择评估。
    ax = axes[1, 1]

    planner_rows = [
        row for row in evaluations
        if row["agent"] == "planner"
    ]
    random_row = next(
        row for row in evaluations
        if row["agent"] == "random"
    )

    steps = column(planner_rows, "step")
    means = column(planner_rows, "mean_return")
    stds = column(planner_rows, "std_return")

    ax.plot(steps, means, marker="o", label="Planner")
    ax.fill_between(
        steps, means - stds, means + stds, alpha=0.2
    )
    ax.axhline(
        float(random_row["mean_return"]),
        color="gray",
        linestyle="--",
        label="Random mean",
    )
    ax.set_title("Selection evaluation: 3 episodes")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return")
    ax.legend()
    ax.grid(alpha=0.3)

    # 独立评估：相同初始条件下的逐回合比较。
    assert [r["seed"] for r in best_test] == [
        r["seed"] for r in last_test
    ]
    np.testing.assert_allclose(
        column(best_test, "random_return"),
        column(last_test, "random_return"),
    )

    ax = axes[1, 2]
    episodes = np.arange(1, len(best_test) + 1)

    ax.plot(
        episodes,
        column(best_test, "random_return"),
        "o--",
        label="Random",
    )
    ax.plot(
        episodes,
        column(best_test, "planner_return"),
        "o-",
        label="Best checkpoint",
    )
    ax.plot(
        episodes,
        column(last_test, "planner_return"),
        "o-",
        label="Last checkpoint",
    )
    ax.set_title("Held-out evaluation: paired episodes")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return")
    ax.set_xticks(episodes)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output_path = run_dir / "training_summary.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    print("Saved:", output_path.resolve())


if __name__ == "__main__":
    main()