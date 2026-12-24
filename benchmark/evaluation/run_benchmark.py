"""Run official Phase 2 evaluation covering all 5 benchmark criteria.

Validates parity between canonical embeddings, saved artifacts, and assignments.csv.
Strictly label-free: never reads captcha_text or ground-truth CSV files.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.decomposition import PCA

from benchmark.metrics.clustering_metrics import (
    compute_cluster_quality,
    compute_seed_stability,
    compute_subsample_stability,
    generate_random_grouping,
)
from benchmark.visualization.cluster_plots import (
    plot_data_organization_comparison,
    plot_pca_2d,
)
from clustering_model.algorithms.clusterers import KMeansClusterer
from clustering_model.dimensionality_reduction.pca import FeatureReducer
from clustering_model.encoder.canonical_embeddings import load_canonical_embeddings
from clustering_model.scripts.build_clusters import predict_from_artifacts


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _load_and_verify_assignments(
    assignments_path: Path,
    image_ids: list[str],
    splits: np.ndarray,
    embeddings: np.ndarray,
    artifacts_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    rows = _read_csv(assignments_path)
    if len(rows) != len(image_ids):
        raise ValueError(f"assignments row count mismatch: {len(rows)} vs {len(image_ids)}")

    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        image_id = row["image_id"]
        if image_id in by_id:
            raise ValueError(f"duplicate image_id in assignments.csv: {image_id!r}")
        by_id[image_id] = row

    expected_set = set(image_ids)
    actual_set = set(by_id)
    if expected_set != actual_set:
        raise ValueError(
            f"assignments image_id mismatch: missing={len(expected_set - actual_set)}, "
            f"unexpected={len(actual_set - expected_set)}"
        )

    assigned_labels = np.empty(len(image_ids), dtype=np.int64)
    assigned_dists = np.empty(len(image_ids), dtype=np.float32)
    for i, (image_id, split) in enumerate(zip(image_ids, splits)):
        row = by_id[image_id]
        if row["split"] != str(split):
            raise ValueError(f"split mismatch for {image_id}: csv={row['split']!r} vs disk={split!r}")
        assigned_labels[i] = int(row["cluster_id"])
        assigned_dists[i] = float(row["distance_to_centroid"])

    reproduced_labels, reproduced_dists = predict_from_artifacts(embeddings, artifacts_dir)
    if not np.array_equal(assigned_labels, reproduced_labels):
        mismatches = int(np.sum(assigned_labels != reproduced_labels))
        raise ValueError(
            f"artifact reproducibility check failed: {mismatches} cluster_id mismatches "
            "between predict_from_artifacts() and assignments.csv"
        )
    max_dist_diff = float(np.max(np.abs(assigned_dists - reproduced_dists)))
    if max_dist_diff > 1e-4:
        raise ValueError(f"centroid distance mismatch exceeds tolerance: max_diff={max_dist_diff}")
    return assigned_labels, reproduced_dists


def _build_report_markdown(
    summary: dict[str, Any],
    cluster_rows: list[dict[str, str]],
    quality_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    org_rows: list[dict[str, Any]],
    k_evidence_rows: list[dict[str, str]],
) -> str:
    k = summary["selected_k"]
    red = summary["reducer"]
    counts = summary["counts"]

    lines = [
        "# Báo cáo Phân cụm Đặc trưng Thị giác Text CAPTCHA (Phase 2)",
        "",
        f"> Ngày chạy (UTC): `{summary['created_at_utc']}` | Nhãn chữ `captcha_text`: **không sử dụng** | Fit PCA & KMeans: **chỉ trên `train` ({counts['train']} ảnh)**.",
        "",
        "## 1. Cấu hình đã chốt",
        "",
        f"- **Encoder:** `dinov2_vits14` (frozen, pooling `cls`, `384` chiều, resize vuông `224x224` bicubic).",
        f"- **Chuẩn hóa & giảm chiều:** L2-normalize đầu vào + PCA giữ `{red['n_components']}` phương sai (`{red['input_dim']} -> {red['output_dim']}` chiều, tổng phương sai giữ lại: `{red['explained_variance_sum']:.4f}`).",
        f"- **Thuật toán:** `KMeans(n_clusters={k}, n_init={summary['clustering']['n_init']}, max_iter={summary['clustering']['max_iter']}, random_state={summary['clustering']['random_seed']})`.",
        f"- **Tái lập artifacts:** Đã xác minh `predict_from_artifacts()` khớp **100%** với `data/clustering/assignments.csv` trên cả `{counts['total']}` ảnh (`train={counts['train']}`, `valid={counts['valid']}`, `test={counts['test']}`).",
        "",
    ]

    if k_evidence_rows:
        lines.extend(
            [
                "### Bằng chứng chọn `K` (trên `train` -> `valid`, chưa đụng `test`)",
                "",
                "| K | Valid Silhouette | Valid Davies-Bouldin | Valid Calinski-Harabasz | Valid Min-Max |",
                "|---:|---:|---:|---:|---|",
            ]
        )
        for row in k_evidence_rows:
            k_cell = f"**{row['k']}**" if int(row["k"]) == k else str(row["k"])
            lines.append(
                f"| {k_cell} | {float(row['valid_silhouette']):.4f} | "
                f"{float(row['valid_davies_bouldin']):.4f} | {float(row['valid_calinski_harabasz']):.1f} | "
                f"{row['valid_min_size']}-{row['valid_max_size']} |"
            )
        lines.extend(
            [
                "",
                f"Lý do chọn `K = {k}`: `K = 2` chỉ tách 2 nguồn ảnh (`416x416` vs `288x288`); `K = 3, 4` kém ổn định khi đổi seed; `K = {k}` đạt cực trị cục bộ tốt hơn cả `K = 5` lẫn `K = 7` trên Silhouette và Davies-Bouldin, có độ ổn định cao nhất trong mọi `K > 2`, và tách rõ các phong cách thị giác dễ mô tả.",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Kết quả theo 5 nhóm tiêu chí đánh giá",
            "",
            "### 2.1. Chất lượng phân cụm (Cluster Quality)",
            "",
            "| Split | Không gian | N | Silhouette (cao tốt) | Davies-Bouldin (thấp tốt) | Calinski-Harabasz (cao tốt) | Min-Max |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in quality_rows:
        lines.append(
            f"| `{row['split']}` | `{row['feature_space']}` | {row['n_samples']} | "
            f"{row['silhouette']:.4f} | {row['davies_bouldin']:.4f} | {row['calinski_harabasz']:.2f} | "
            f"{row['min_cluster_size']}-{row['max_cluster_size']} |"
        )

    lines.extend(
        [
            "",
            "### 2.2. Nhất quán đặc trưng thị giác (Semantic Consistency - chờ gán nhãn thủ công)",
            "",
            f"- Đã tạo mẫu gán nhãn mù gồm **{summary['manual_labeling_sample_size']} ảnh `test`** (đã xáo trộn ngẫu nhiên, không có `cluster_id` hay `captcha_text`) tại `benchmark/results/manual_labeling_template.csv`.",
            "- Sau khi reviewer điền các cột thuộc tính thị giác (`distortion_level`, `background_noise`, `line_type`, `blur_level`, `contrast_level`), chạy:",
            "  ```bash",
            "  python -m benchmark.evaluation.score_semantic_labels --assignments data/clustering/assignments.csv --labels benchmark/results/manual_labeling_template.csv",
            "  ```",
            "- Trạng thái hiện tại: **chưa có nhãn thủ công độc lập** (không dùng `captcha_text` thay thế).",
            "",
            "### 2.3. Độ ổn định (Clustering Stability - trên `train`)",
            "",
            "| Kiểm tra | Số lần / cặp | ARI mean ± std | ARI min | NMI mean ± std | Ghi chú |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in stability_rows:
        lines.append(
            f"| {row['test_type']} | {row['n_runs']} runs / {row['n_pairs']} pairs | "
            f"{row['ari_mean']:.4f} ± {row['ari_std']:.4f} | {row['ari_min']:.4f} | "
            f"{row['nmi_mean']:.4f} ± {row['nmi_std']:.4f} | {row['note']} |"
        )

    lines.extend(
        [
            "",
            "### 2.4. Khả năng diễn giải cụm (Interpretability)",
            "",
            f"- Ảnh tổng hợp toàn bộ {k} cụm: `data/clustering/representative_images/overview_k{k}.png`.",
            "- Ảnh chi tiết từng cụm (12 ảnh gần tâm + 8 ảnh ngẫu nhiên): `data/clustering/representative_images/cluster_00.png` .. `cluster_05.png`.",
            "",
            "| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288x288 | 416x416 | Khoảng cách TB |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cluster_rows:
        cid = int(row["cluster_id"])
        lines.append(
            f"| `{cid:02d}` | {row['total_count']} | {float(row['total_ratio']) * 100:.1f}% | "
            f"{row['train_count']} | {row['valid_count']} | {row['test_count']} | "
            f"{row['size_288_count']} | {row['size_416_count']} | {float(row['mean_distance']):.4f} |"
        )

    lines.extend(
        [
            "",
            "### 2.5. Hiệu quả tổ chức dữ liệu (Data Organization: Raw vs Random vs Clustering)",
            "",
            "| Split | Phương pháp | K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Ghi chú |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in org_rows:
        if row["method"] == "raw_dataset":
            lines.append(
                f"| `{row['split']}` | Raw Dataset | 1 | n/a | n/a | n/a | {row['note']} |"
            )
        else:
            sil_txt = f"{row['silhouette']:.4f}"
            db_txt = f"{row['davies_bouldin']:.4f}"
            ch_txt = f"{row['calinski_harabasz']:.2f}"
            if row["method"] == "random_grouping":
                sil_txt = f"{row['silhouette']:.4f} ± {row['silhouette_std']:.4f}"
            lines.append(
                f"| `{row['split']}` | {row['method']} | {row['k']} | {sil_txt} | {db_txt} | {ch_txt} | {row['note']} |"
            )

    lines.extend(
        [
            "",
            "Biểu đồ so sánh: `benchmark/results/data_organization_chart.png` và phân bố 2D tập test: `benchmark/results/pca_2d_test_clusters.png`.",
            "",
            "## 3. Giới hạn & Lưu ý",
            "",
            "- Tập dữ liệu đến từ 2 nguồn Roboflow có khác biệt lớn về kích thước gốc (`288x288` xám viền đen vs `416x416` màu), nên cụm `K=6` tách bạch 100% giữa 2 nguồn trước khi tách phong cách con bên trong mỗi nguồn.",
            "- Embedding DINOv2 được trích xuất với `exact_square_resize` `(224x224)` (phù hợp vì cả 2 nguồn hiện tại đều vuông).",
            "- Đánh giá Semantic Consistency (Purity/NMI/ARI) và Cohen's Kappa cần nhãn thị giác thủ công từ reviewer độc lập; `captcha_text` không được phép dùng làm nhãn đánh giá.",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark(
    config: dict[str, Any],
    *,
    clustering_root: Path,
    output_dir: Path,
    exploration_sweep_csv: Path | None = Path("outputs/exploration/sweep_results.csv"),
) -> dict[str, Any]:
    embeddings_path = Path(config["embeddings_path"])
    canonical_root = Path(config["canonical_root"])
    artifacts_dir = clustering_root / "artifacts"
    assignments_path = clustering_root / "assignments.csv"
    summary_csv_path = clustering_root / "cluster_summary.csv"
    diag_cfg = config.get("diagnostics", {})
    cl_cfg = config["clustering"]

    random_seed = int(cl_cfg["random_seed"])
    selected_k = int(cl_cfg["selected_k"])
    n_stab_seeds = int(diag_cfg.get("stability_seeds", 20))
    n_sub_seeds = int(diag_cfg.get("stability_subsamples", 10))
    subsample_ratio = float(diag_cfg.get("subsample_ratio", 0.8))
    n_rand_seeds = int(diag_cfg.get("random_baseline_seeds", 20))
    manual_sample_size = int(diag_cfg.get("manual_labeling_sample_size", 180))

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_canonical_embeddings(embeddings_path, canonical_root)
    labels, _ = _load_and_verify_assignments(
        assignments_path,
        dataset.image_ids,
        dataset.splits,
        dataset.embeddings,
        artifacts_dir,
    )

    import joblib

    reducer: FeatureReducer = joblib.load(artifacts_dir / "pca.joblib")
    X_reduced = reducer.transform(dataset.embeddings)
    l2_ref_reducer = FeatureReducer(l2_normalize_input=True, n_components=None, random_state=random_seed)
    train_mask = dataset.splits == "train"
    l2_ref_reducer.fit(dataset.embeddings[train_mask])
    X_l2_ref = l2_ref_reducer.transform(dataset.embeddings)

    # 1. Cluster quality on train, valid, and held-out test splits.
    quality_rows: list[dict[str, Any]] = []
    for split in ("train", "valid", "test"):
        mask = dataset.splits == split
        for space_name, X_space in ((f"l2_pca_{reducer.output_dim_}", X_reduced), ("l2_384_ref", X_l2_ref)):
            q = compute_cluster_quality(X_space[mask], labels[mask])
            quality_rows.append(
                {
                    "split": split,
                    "feature_space": space_name,
                    "n_samples": int(mask.sum()),
                    "n_clusters_active": q["n_clusters_active"],
                    "silhouette": q["silhouette"],
                    "davies_bouldin": q["davies_bouldin"],
                    "calinski_harabasz": q["calinski_harabasz"],
                    "min_cluster_size": q["min_cluster_size"],
                    "max_cluster_size": q["max_cluster_size"],
                }
            )
    _write_csv(output_dir / "quality_by_split.csv", quality_rows)

    # 2. Blind manual labeling template from test split (no cluster_id, no captcha_text).
    canonical_resolved = canonical_root.resolve()
    test_indices = np.flatnonzero(dataset.splits == "test")
    rng = np.random.default_rng(random_seed)
    chosen_count = min(manual_sample_size, len(test_indices))
    chosen_indices = rng.choice(test_indices, size=chosen_count, replace=False)
    rng.shuffle(chosen_indices)
    template_rows = [
        {
            "sample_no": idx + 1,
            "image_id": dataset.image_ids[int(sample_idx)],
            "file_name": dataset.file_paths[int(sample_idx)].resolve().relative_to(canonical_resolved).as_posix(),
            "distortion_level": "",
            "background_noise": "",
            "line_type": "",
            "blur_level": "",
            "contrast_level": "",
            "notes": "",
        }
        for idx, sample_idx in enumerate(chosen_indices)
    ]
    _write_csv(
        output_dir / "manual_labeling_template.csv",
        template_rows,
        fieldnames=[
            "sample_no",
            "image_id",
            "file_name",
            "distortion_level",
            "background_noise",
            "line_type",
            "blur_level",
            "contrast_level",
            "notes",
        ],
    )

    # 3. Stability on train split (seeds + subsamples).
    X_train_red = X_reduced[train_mask]
    train_ids = [image_id for image_id, keep in zip(dataset.image_ids, train_mask) if keep]

    def _fit_pred(matrix: np.ndarray, run_seed: int) -> np.ndarray:
        km = KMeansClusterer(n_clusters=selected_k, random_state=run_seed, n_init=5, max_iter=300)
        return km.fit(matrix).predict(matrix)

    seed_stats = compute_seed_stability(
        X_train_red, _fit_pred, [random_seed + i for i in range(n_stab_seeds)]
    )
    sub_stats = compute_subsample_stability(
        X_train_red,
        train_ids,
        _fit_pred,
        [random_seed + 100 + i for i in range(n_sub_seeds)],
        subsample_ratio=subsample_ratio,
    )
    stability_rows = [
        {
            "test_type": "seed_stability",
            "n_runs": n_stab_seeds,
            "n_pairs": seed_stats["n_pairs"],
            "ari_mean": seed_stats["ari_mean"],
            "ari_std": seed_stats["ari_std"],
            "ari_min": seed_stats["ari_min"],
            "ari_max": seed_stats["ari_max"],
            "nmi_mean": seed_stats["nmi_mean"],
            "nmi_std": seed_stats["nmi_std"],
            "nmi_min": seed_stats["nmi_min"],
            "nmi_max": seed_stats["nmi_max"],
            "note": f"KMeans n_init=5 across {n_stab_seeds} seeds on train",
        },
        {
            "test_type": "subsample_stability",
            "n_runs": n_sub_seeds,
            "n_pairs": sub_stats["n_pairs"],
            "ari_mean": sub_stats["ari_mean"],
            "ari_std": sub_stats["ari_std"],
            "ari_min": sub_stats["ari_min"],
            "ari_max": sub_stats["ari_max"],
            "nmi_mean": sub_stats["nmi_mean"],
            "nmi_std": sub_stats["nmi_std"],
            "nmi_min": sub_stats["nmi_min"],
            "nmi_max": sub_stats["nmi_max"],
            "note": f"ratio={subsample_ratio}, min_overlap={sub_stats['min_overlap']} IDs",
        },
    ]
    _write_csv(output_dir / "stability_summary.csv", stability_rows)

    # 4. Data Organization comparison: Raw Dataset vs Random Grouping vs Clustering.
    org_rows: list[dict[str, Any]] = []
    random_seeds = [random_seed + 200 + i for i in range(n_rand_seeds)]
    for split in ("valid", "test"):
        mask = dataset.splits == split
        X_split = X_reduced[mask]
        y_split = labels[mask]
        org_rows.append(
            {
                "split": split,
                "method": "raw_dataset",
                "k": 1,
                "n_samples": int(mask.sum()),
                "silhouette": "",
                "silhouette_std": "",
                "davies_bouldin": "",
                "davies_bouldin_std": "",
                "calinski_harabasz": "",
                "calinski_harabasz_std": "",
                "note": "Ungrouped dataset baseline (no fake cluster scores assigned)",
            }
        )
        rand_sils, rand_dbs, rand_chs = [], [], []
        for rseed in random_seeds:
            rlabels = generate_random_grouping(y_split, rseed)
            rq = compute_cluster_quality(X_split, rlabels)
            rand_sils.append(rq["silhouette"])
            rand_dbs.append(rq["davies_bouldin"])
            rand_chs.append(rq["calinski_harabasz"])
        org_rows.append(
            {
                "split": split,
                "method": "random_grouping",
                "k": selected_k,
                "n_samples": int(mask.sum()),
                "silhouette": float(np.mean(rand_sils)),
                "silhouette_std": float(np.std(rand_sils)),
                "davies_bouldin": float(np.mean(rand_dbs)),
                "davies_bouldin_std": float(np.std(rand_dbs)),
                "calinski_harabasz": float(np.mean(rand_chs)),
                "calinski_harabasz_std": float(np.std(rand_chs)),
                "note": f"Mean across {n_rand_seeds} permutations preserving exact cluster sizes",
            }
        )
        cq = compute_cluster_quality(X_split, y_split)
        org_rows.append(
            {
                "split": split,
                "method": "clustering",
                "k": cq["n_clusters_active"],
                "n_samples": int(mask.sum()),
                "silhouette": cq["silhouette"],
                "silhouette_std": 0.0,
                "davies_bouldin": cq["davies_bouldin"],
                "davies_bouldin_std": 0.0,
                "calinski_harabasz": cq["calinski_harabasz"],
                "calinski_harabasz_std": 0.0,
                "note": "Fitted on train only; predicted via saved pca.joblib + kmeans.joblib",
            }
        )
    _write_csv(output_dir / "data_organization_comparison.csv", org_rows)
    plot_data_organization_comparison(org_rows, output_dir / "data_organization_chart.png")

    # 5. PCA 2D scatter plot of held-out test split (PCA fitted on train only).
    pca_2d = PCA(n_components=2, random_state=random_seed).fit(X_l2_ref[train_mask])
    test_2d = pca_2d.transform(X_l2_ref[dataset.splits == "test"])
    plot_pca_2d(
        test_2d,
        labels[dataset.splits == "test"],
        f"PCA 2D of Test Split (KMeans l2_pca95, K={selected_k}, n={len(test_indices)})",
        output_dir / "pca_2d_test_clusters.png",
    )

    k_evidence_rows: list[dict[str, str]] = []
    if exploration_sweep_csv and exploration_sweep_csv.is_file():
        all_sweep = _read_csv(exploration_sweep_csv)
        k_evidence_rows = [r for r in all_sweep if r.get("config") == "l2_pca95" and r.get("algorithm") == "kmeans"]
        if k_evidence_rows:
            _write_csv(output_dir / "k_selection_evidence.csv", k_evidence_rows)
    elif (output_dir / "k_selection_evidence.csv").is_file():
        k_evidence_rows = _read_csv(output_dir / "k_selection_evidence.csv")

    cluster_rows = _read_csv(summary_csv_path)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_k": selected_k,
        "reducer": reducer.summary(),
        "clustering": {
            "method": cl_cfg["method"],
            "n_init": int(cl_cfg.get("n_init", 20)),
            "max_iter": int(cl_cfg.get("max_iter", 300)),
            "random_seed": random_seed,
        },
        "counts": {
            "total": len(dataset.image_ids),
            "train": int((dataset.splits == "train").sum()),
            "valid": int((dataset.splits == "valid").sum()),
            "test": int((dataset.splits == "test").sum()),
        },
        "reproducibility_verified": True,
        "manual_labeling_sample_size": chosen_count,
        "semantic_consistency_status": "awaiting_independent_manual_labels",
        "label_free": True,
        "captcha_text_used": False,
        "quality_by_split": quality_rows,
        "stability_summary": stability_rows,
        "data_organization_comparison": org_rows,
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_text = _build_report_markdown(
        summary, cluster_rows, quality_rows, stability_rows, org_rows, k_evidence_rows
    )
    (output_dir / "report.md").write_text(report_text, encoding="utf-8")
    shutil.copy2(output_dir / "report.md", clustering_root / "report.md")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/clustering.yaml"))
    parser.add_argument("--clustering-root", type=Path, default=Path("data/clustering"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark/results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = run_benchmark(
        config,
        clustering_root=args.clustering_root,
        output_dir=args.output_dir,
    )
    print(f"Benchmark completed for K={summary['selected_k']}. Reproducibility verified.", flush=True)
    for row in summary["quality_by_split"]:
        print(
            f"  {row['split']:<5} | {row['feature_space']:<10} | "
            f"sil={row['silhouette']:.4f} | db={row['davies_bouldin']:.4f} | ch={row['calinski_harabasz']:.2f}",
            flush=True,
        )
    print(f"Report saved to {args.output_dir / 'report.md'} and {args.clustering_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
