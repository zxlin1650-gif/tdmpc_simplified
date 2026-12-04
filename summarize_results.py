import csv
import statistics
from pathlib import Path


def main():
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    summaries = []
    reference_seeds = None
    reference_random = None

    for training_seed in range(3):
        path = (
            Path("runs")
            / f"lr1e-4_seed{training_seed}"
            / "final_cpu_seed30000_n30.csv"
        )

        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        seeds = [int(row["seed"]) for row in rows]
        random_returns = [
            float(row["random_return"]) for row in rows
        ]
        planner_returns = [
            float(row["planner_return"]) for row in rows
        ]

        assert seeds == list(range(30000, 30030)), path

        if reference_seeds is None:
            reference_seeds = seeds
            reference_random = random_returns
        else:
            assert seeds == reference_seeds
            assert random_returns == reference_random

        differences = [
            planner - random
            for planner, random in zip(
                planner_returns, random_returns
            )
        ]

        summaries.append({
            "training_seed": training_seed,
            "episodes": len(rows),
            "planner_mean": statistics.mean(planner_returns),
            # 与评估脚本的 numpy.std 默认定义一致。
            "planner_episode_std": statistics.pstdev(
                planner_returns
            ),
            "random_mean": statistics.mean(random_returns),
            "random_episode_std": statistics.pstdev(
                random_returns
            ),
            "mean_paired_difference": statistics.mean(
                differences
            ),
        })

    csv_path = output_dir / "final_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summaries[0])
        )
        writer.writeheader()
        writer.writerows(summaries)

    seed_means = [
        row["planner_mean"] for row in summaries
    ]
    overall_mean = statistics.mean(seed_means)
    across_seed_std = statistics.stdev(seed_means)

    lines = [
        "# Final evaluation results",
        "",
        "- Environment: Pendulum-v1",
        "- Training device: NVIDIA RTX 4090",
        "- Evaluation device: CPU",
        "- Learning rate: 1e-4",
        "- Training steps per seed: 20,000",
        "- Training seeds: 0, 1, 2",
        "- Evaluation seeds: 30000–30029",
        "- Planning horizon: 5",
        "- Candidate sequences: 256",
        "- Terminal Q: enabled",
        "- Checkpoint: best selected by training-time evaluation",
        "",
        "| Training seed | Planner mean | Episode std | "
        "Random mean | Mean paired difference |",
        "| --- | --- | --- | --- | --- |",
    ]

    for row in summaries:
        lines.append(
            f"| {row['training_seed']} "
            f"| {row['planner_mean']:.2f} "
            f"| {row['planner_episode_std']:.2f} "
            f"| {row['random_mean']:.2f} "
            f"| {row['mean_paired_difference']:+.2f} |"
        )

    lines.extend([
        "",
        f"Mean return across training seeds: {overall_mean:.2f}",
        "",
        f"Sample standard deviation across training-seed "
        f"means: {across_seed_std:.2f}",
        "",
        "Episode std uses population standard deviation "
        "(ddof=0), matching the evaluation script. "
        "Across-seed std uses sample standard deviation "
        "(ddof=1). Neither is a confidence interval.",
        "",
        "All three models use the same evaluation initial "
        "conditions. These are three training runs, not "
        "90 independent training runs.",
    ])

    report_path = output_dir / "final_results.md"
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(
        f"Across-seed return: {overall_mean:.2f} "
        f"+/- {across_seed_std:.2f}"
    )
    print("Saved:", csv_path.resolve())
    print("Saved:", report_path.resolve())


if __name__ == "__main__":
    main()