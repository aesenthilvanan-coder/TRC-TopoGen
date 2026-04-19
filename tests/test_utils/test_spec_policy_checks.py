"""Config policy checks used by verify_platform_spec."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from trc_topogen.utils.spec_policy_checks import (
    collect_activity_early_stopping_errors,
    collect_chembl_confidence_errors,
    collect_compound_source_file_warnings,
    collect_compound_split_artifact_warnings,
    collect_data_processing_bounds_errors,
    collect_docking_asset_warnings,
    collect_docking_engine_errors,
    collect_docking_parallel_jobs_errors,
    collect_evaluation_reference_warnings,
    collect_evaluation_sample_size_errors,
    collect_experiment_top2a_consistency_warnings,
    collect_filter_hard_bounds_errors,
    collect_filters_scaffold_and_novelty_errors,
    collect_genomics_bin_size_errors,
    collect_genomics_blacklist_warnings,
    collect_genomics_mappability_errors,
    collect_generator_kl_anneal_errors,
    collect_conformer_generation_errors,
    collect_docking_vina_errors,
    collect_processing_vs_filter_heavy_atom_warnings,
    collect_proxy_label_metadata_errors,
    collect_rescoring_weight_errors,
    collect_reward_asset_warnings,
    collect_reward_novelty_threshold_errors,
    collect_reward_threshold_errors,
    collect_rl_baseline_ema_errors,
    collect_rl_context_policy_errors,
    collect_rl_loop_errors,
    collect_rl_non_negative_coeff_errors,
    collect_rl_ppo_and_scaffold_errors,
    collect_split_fraction_errors,
    collect_split_strategy_errors,
    collect_target_encoder_errors,
    collect_temporal_split_year_errors,
    collect_toxicity_early_stopping_errors,
    collect_trap_early_stopping_errors,
)


def test_filter_hard_bounds_error() -> None:
    cfg = OmegaConf.create(
        {
            "filters": {
                "hard_filters": {
                    "min_molecular_weight": 800.0,
                    "max_molecular_weight": 200.0,
                    "min_heavy_atoms": 10,
                    "max_heavy_atoms": 60,
                }
            }
        }
    )
    err = collect_filter_hard_bounds_errors(cfg)
    assert any("min_molecular_weight" in e for e in err)


def test_data_processing_bounds_error() -> None:
    cfg = OmegaConf.create({"data": {"processing": {"min_heavy_atoms": 50, "max_heavy_atoms": 20}}})
    err = collect_data_processing_bounds_errors(cfg)
    assert len(err) == 1


def test_genomics_blacklist_warning(tmp_path: Path) -> None:
    root = tmp_path
    cfg = OmegaConf.create({"data": {"genomics": {"blacklist_regions": "data/missing_blacklist.bed"}}})
    w = collect_genomics_blacklist_warnings(root, cfg)
    assert len(w) == 1


def test_docking_vina_bad_exhaustiveness() -> None:
    cfg = OmegaConf.create(
        {
            "docking": {
                "top1_complex": {
                    "exhaustiveness": 0,
                    "num_modes": 9,
                    "energy_range": 4.0,
                    "box": {"size_x": 10.0, "size_y": 10.0, "size_z": 10.0},
                }
            }
        }
    )
    err = collect_docking_vina_errors(cfg)
    assert any("exhaustiveness" in e for e in err)


def test_docking_vina_non_positive_energy_range() -> None:
    cfg = OmegaConf.create(
        {
            "docking": {
                "top1_complex": {
                    "exhaustiveness": 8,
                    "num_modes": 9,
                    "energy_range": 0.0,
                    "box": {"size_x": 10.0, "size_y": 10.0, "size_z": 10.0},
                }
            }
        }
    )
    err = collect_docking_vina_errors(cfg)
    assert any("energy_range" in e for e in err)


def test_conformer_generation_zero_conformers() -> None:
    cfg = OmegaConf.create({"docking": {"conformer_generation": {"num_conformers": 0, "max_attempts": 200}}})
    err = collect_conformer_generation_errors(cfg)
    assert any("num_conformers" in e for e in err)


def test_temporal_split_year_order_error() -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "splits": {
                    "strategy": "temporal_split",
                    "temporal": {"train_before_year": 2022, "val_end_year": 2018},
                }
            }
        }
    )
    err = collect_temporal_split_year_errors(cfg)
    assert len(err) == 1


def test_temporal_split_year_skipped_for_scaffold() -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "splits": {
                    "strategy": "scaffold_split",
                    "temporal": {"train_before_year": 2022, "val_end_year": 2018},
                }
            }
        }
    )
    assert collect_temporal_split_year_errors(cfg) == []


def test_genomics_bin_size_non_positive() -> None:
    cfg = OmegaConf.create({"data": {"genomics": {"bin_size_kb": 0}}})
    assert len(collect_genomics_bin_size_errors(cfg)) == 1


def test_evaluation_sample_size_zero() -> None:
    cfg = OmegaConf.create({"evaluation": {"generative": {"sample_size": 0}}})
    assert len(collect_evaluation_sample_size_errors(cfg)) == 1


def test_docking_engine_unsupported() -> None:
    cfg = OmegaConf.create({"docking": {"engine": "gold", "parallel_jobs": 1}})
    assert len(collect_docking_engine_errors(cfg)) == 1


def test_rl_negative_lr() -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"lr": -1e-5, "entropy_coeff": 0.01}}})
    assert any("lr" in e for e in collect_rl_non_negative_coeff_errors(cfg))


def test_reward_novelty_threshold_out_of_range() -> None:
    cfg = OmegaConf.create({"reward": {"components": {"novelty": {"novelty_threshold": 1.5}}}})
    assert len(collect_reward_novelty_threshold_errors(cfg)) == 1


def test_filters_scaffold_frequency_out_of_range() -> None:
    cfg = OmegaConf.create(
        {
            "filters": {
                "scaffold_filters": {"max_scaffold_frequency": 1.5, "min_scaffold_diversity": 0.5},
                "novelty": {"min_tanimoto_distance_to_training": 0.4},
            }
        }
    )
    assert any("max_scaffold_frequency" in e for e in collect_filters_scaffold_and_novelty_errors(cfg))


def test_docking_parallel_jobs_zero() -> None:
    cfg = OmegaConf.create({"docking": {"parallel_jobs": 0}})
    assert len(collect_docking_parallel_jobs_errors(cfg)) == 1


def test_generator_kl_anneal_order_error() -> None:
    cfg = OmegaConf.create(
        {
            "training": {
                "generator_pretrain": {
                    "kl_annealing": True,
                    "kl_start": 0.9,
                    "kl_end": 0.1,
                }
            }
        }
    )
    err = collect_generator_kl_anneal_errors(cfg)
    assert any("kl_start" in e and "kl_end" in e for e in err)


def test_generator_kl_anneal_out_of_range() -> None:
    cfg = OmegaConf.create(
        {
            "training": {
                "generator_pretrain": {"kl_annealing": True, "kl_start": 0.0, "kl_end": 1.5},
            }
        }
    )
    err = collect_generator_kl_anneal_errors(cfg)
    assert any("kl_end" in e for e in err)


def test_rl_context_mode_unknown(tmp_path: Path) -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"context_mode": "invalid_mode"}}})
    assert len(collect_rl_context_policy_errors(tmp_path, cfg)) == 1


def test_rl_context_cancer_subtype_requires_fields() -> None:
    cfg = OmegaConf.create(
        {
            "training": {
                "rl_optimization": {
                    "context_mode": "cancer_subtype",
                    "cancer_context_column": None,
                    "cancer_context_value": "LUAD",
                }
            }
        }
    )
    err = collect_rl_context_policy_errors(Path("."), cfg)
    assert any("cancer_context_column" in e for e in err)


def test_rl_context_cancer_subtype_ok() -> None:
    cfg = OmegaConf.create(
        {
            "training": {
                "rl_optimization": {
                    "context_mode": "cancer_subtype",
                    "cancer_context_column": "tissue",
                    "cancer_context_value": "LUAD",
                }
            }
        }
    )
    assert collect_rl_context_policy_errors(Path("."), cfg) == []


def test_rl_context_custom_requires_file(tmp_path: Path) -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"context_mode": "custom", "custom_context_file": None}}})
    assert any("custom_context_file" in e for e in collect_rl_context_policy_errors(tmp_path, cfg))


def test_rl_context_custom_file_ok(tmp_path: Path) -> None:
    p = tmp_path / "ctx.npy"
    import numpy as np

    np.save(p, np.zeros(8, dtype=np.float32))
    cfg = OmegaConf.create(
        {
            "training": {
                "rl_optimization": {"context_mode": "custom", "custom_context_file": str(p.relative_to(tmp_path))}
            }
        }
    )
    assert collect_rl_context_policy_errors(tmp_path, cfg) == []


def test_rl_ppo_clip_invalid() -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"ppo_clip": 1.5, "max_same_scaffold_fraction": 0.3}}})
    assert any("ppo_clip" in e for e in collect_rl_ppo_and_scaffold_errors(cfg))


def test_rl_scaffold_fraction_invalid() -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"ppo_clip": 0.2, "max_same_scaffold_fraction": 0.0}}})
    assert any("max_same_scaffold_fraction" in e for e in collect_rl_ppo_and_scaffold_errors(cfg))


def test_rescoring_negative_weight() -> None:
    cfg = OmegaConf.create(
        {"docking": {"rescoring": {"use_ml_rescore": True, "vina_weight": -0.1, "ml_weight": 0.5}}}
    )
    assert len(collect_rescoring_weight_errors(cfg)) == 1


def test_reward_threshold_min_qed_out_of_range() -> None:
    cfg = OmegaConf.create({"reward": {"thresholds": {"min_qed": 1.5, "min_topo_binding": 0.4, "min_validity": 1.0, "max_sa": 5.0}}})
    err = collect_reward_threshold_errors(cfg)
    assert any("min_qed" in e for e in err)


def test_target_encoder_empty() -> None:
    cfg = OmegaConf.create({"model": {"target_encoder": {"targets": {}}}})
    assert len(collect_target_encoder_errors(cfg)) == 1


def test_rl_baseline_ema_invalid() -> None:
    assert len(collect_rl_baseline_ema_errors(OmegaConf.create({"training": {"rl_optimization": {"baseline_ema": 0.0}}}))) == 1
    assert len(collect_rl_baseline_ema_errors(OmegaConf.create({"training": {"rl_optimization": {"baseline_ema": 1.1}}}))) == 1


def test_processing_vs_filter_heavy_atom_warning() -> None:
    cfg = OmegaConf.create(
        {
            "data": {"processing": {"max_heavy_atoms": 80}},
            "filters": {"hard_filters": {"max_heavy_atoms": 60}},
        }
    )
    w = collect_processing_vs_filter_heavy_atom_warnings(cfg)
    assert len(w) == 1 and "max_heavy_atoms" in w[0]


def test_compound_source_bindingdb_warning(tmp_path: Path) -> None:
    root = tmp_path
    cfg = OmegaConf.create(
        {"data": {"compound_sources": {"bindingdb": {"enabled": True, "file": "data/raw/bindingdb/missing.tsv"}}}}
    )
    w = collect_compound_source_file_warnings(root, cfg)
    assert len(w) == 1 and "bindingdb" in w[0]


def test_split_strategy_unknown() -> None:
    cfg = OmegaConf.create({"data": {"splits": {"strategy": "random_split"}}})
    err = collect_split_strategy_errors(cfg)
    assert len(err) == 1 and "random_split" in err[0]


def test_split_strategy_ok() -> None:
    for s in ("scaffold_split", "temporal_split"):
        cfg = OmegaConf.create({"data": {"splits": {"strategy": s}}})
        assert collect_split_strategy_errors(cfg) == []


def test_activity_early_stopping_rmse_with_classification() -> None:
    cfg = OmegaConf.create(
        {
            "model": {"activity_predictor": {"task": "classification"}},
            "training": {"activity_predictor": {"early_stopping_metric": "val_rmse"}},
        }
    )
    err = collect_activity_early_stopping_errors(cfg)
    assert len(err) == 1 and "classification" in err[0]


def test_trap_early_stopping_rmse_with_classification() -> None:
    cfg = OmegaConf.create(
        {
            "model": {"trap_predictor": {"task": "classification"}},
            "training": {"trap_predictor": {"early_stopping_metric": "val_rmse"}},
        }
    )
    assert len(collect_trap_early_stopping_errors(cfg)) == 1


def test_toxicity_early_stopping_rmse_with_classification() -> None:
    cfg = OmegaConf.create(
        {
            "model": {"toxicity_predictor": {"task": "classification"}},
            "training": {"toxicity_predictor": {"early_stopping_metric": "val_rmse"}},
        }
    )
    assert len(collect_toxicity_early_stopping_errors(cfg)) == 1


def test_rl_loop_errors_zero_iterations() -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"num_iterations": 0, "molecules_per_iter": 64}}})
    err = collect_rl_loop_errors(cfg)
    assert any("num_iterations" in e for e in err)


def test_rl_loop_errors_zero_batch() -> None:
    cfg = OmegaConf.create({"training": {"rl_optimization": {"num_iterations": 10, "molecules_per_iter": 0}}})
    err = collect_rl_loop_errors(cfg)
    assert any("molecules_per_iter" in e for e in err)


def test_genomics_mappability_out_of_range() -> None:
    cfg = OmegaConf.create({"data": {"genomics": {"min_mappability": 1.5}}})
    assert len(collect_genomics_mappability_errors(cfg)) == 1


def test_genomics_mappability_ok() -> None:
    cfg = OmegaConf.create({"data": {"genomics": {"min_mappability": 0.8}}})
    assert collect_genomics_mappability_errors(cfg) == []


def test_experiment_top2a_consistency_warning() -> None:
    cfg = OmegaConf.create(
        {"experiment": {"targets": ["TOP1", "TOP2A"], "enable_top2a": False}},
    )
    w = collect_experiment_top2a_consistency_warnings(cfg)
    assert len(w) == 1


def test_activity_early_stopping_ok_for_classification() -> None:
    cfg = OmegaConf.create(
        {
            "model": {"activity_predictor": {"task": "classification"}},
            "training": {"activity_predictor": {"early_stopping_metric": "val_compute_auroc"}},
        }
    )
    assert collect_activity_early_stopping_errors(cfg) == []


def test_evaluation_reference_warning(tmp_path: Path) -> None:
    root = tmp_path
    cfg = OmegaConf.create({"evaluation": {"generative": {"reference_set": "data/eval/ref.pkl"}}})
    w = collect_evaluation_reference_warnings(root, cfg)
    assert len(w) == 1 and "ref.pkl" in w[0]


def test_proxy_label_metadata_errors(tmp_path: Path) -> None:
    root = tmp_path
    assert collect_proxy_label_metadata_errors(root) == []
    meta = root / "data" / "processed" / "trc_scores"
    meta.mkdir(parents=True)
    (meta / "label_generation_config.json").write_text('{"config_hash": "x"}', encoding="utf-8")
    err = collect_proxy_label_metadata_errors(root)
    assert len(err) == 1 and "proxy_label_version" in err[0]


def test_proxy_label_metadata_missing_config_hash(tmp_path: Path) -> None:
    root = tmp_path
    meta = root / "data" / "processed" / "trc_scores"
    meta.mkdir(parents=True)
    (meta / "label_generation_config.json").write_text('{"proxy_label_version": "v1"}', encoding="utf-8")
    err = collect_proxy_label_metadata_errors(root)
    assert any("config_hash" in e for e in err)


def test_proxy_label_metadata_ok(tmp_path: Path) -> None:
    root = tmp_path
    meta = root / "data" / "processed" / "trc_scores"
    meta.mkdir(parents=True)
    (meta / "label_generation_config.json").write_text(
        '{"proxy_label_version": "1.0", "config_hash": "abc"}', encoding="utf-8"
    )
    assert collect_proxy_label_metadata_errors(root) == []


def test_chembl_confidence_below_7_errors() -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "compound_sources": {
                    "chembl": {"enabled": True, "confidence_score_cutoff": 6},
                }
            }
        }
    )
    err = collect_chembl_confidence_errors(cfg)
    assert err and "7" in err[0]


def test_chembl_disabled_no_error() -> None:
    cfg = OmegaConf.create(
        {"data": {"compound_sources": {"chembl": {"enabled": False, "confidence_score_cutoff": 4}}}}
    )
    assert collect_chembl_confidence_errors(cfg) == []


def test_chembl_cutoff_ok() -> None:
    cfg = OmegaConf.create(
        {"data": {"compound_sources": {"chembl": {"enabled": True, "confidence_score_cutoff": 7}}}}
    )
    assert collect_chembl_confidence_errors(cfg) == []


def test_docking_asset_warnings_missing_files(tmp_path: Path) -> None:
    root = tmp_path
    cfg = OmegaConf.create(
        {
            "docking": {
                "top1_complex": {"prepared_receptor": "data/external/missing1.pdbqt"},
                "top2a_complex": {"prepared_receptor": "data/external/missing2.pdbqt"},
                "rescoring": {"use_ml_rescore": True, "ml_rescore_model": "models/missing.pkl"},
            }
        }
    )
    w = collect_docking_asset_warnings(root, cfg)
    assert len(w) == 3
    assert any("missing1" in s for s in w)
    assert any("missing.pkl" in s for s in w)


def test_reward_novelty_reference_warning(tmp_path: Path) -> None:
    root = tmp_path
    cfg = OmegaConf.create(
        {"reward": {"components": {"novelty": {"reference_set": "data/processed/compounds/missing.pkl"}}}}
    )
    w = collect_reward_asset_warnings(root, cfg)
    assert len(w) == 1 and "missing.pkl" in w[0]


def test_reward_novelty_reference_ok(tmp_path: Path) -> None:
    root = tmp_path
    p = root / "ref.pkl"
    p.write_bytes(b"\0")
    cfg = OmegaConf.create({"reward": {"components": {"novelty": {"reference_set": str(p.relative_to(root))}}}})
    assert collect_reward_asset_warnings(root, cfg) == []


def test_split_fraction_errors_when_not_one() -> None:
    cfg = OmegaConf.create({"data": {"splits": {"train_frac": 0.7, "val_frac": 0.2, "test_frac": 0.05}}})
    err = collect_split_fraction_errors(cfg)
    assert len(err) == 1
    assert "expected 1.0" in err[0]


def test_split_fraction_ok() -> None:
    cfg = OmegaConf.create({"data": {"splits": {"train_frac": 0.8, "val_frac": 0.1, "test_frac": 0.1}}})
    assert collect_split_fraction_errors(cfg) == []


def test_compound_split_artifact_warning(tmp_path: Path) -> None:
    root = tmp_path
    comp = root / "data" / "processed" / "compounds"
    comp.mkdir(parents=True)
    (comp / "train.parquet").write_bytes(b"notreal")
    w = collect_compound_split_artifact_warnings(root)
    assert len(w) == 1 and "split_ids" in w[0]


def test_compound_split_artifact_ok(tmp_path: Path) -> None:
    root = tmp_path
    comp = root / "data" / "processed" / "compounds"
    comp.mkdir(parents=True)
    (comp / "train.parquet").write_bytes(b"x")
    (comp / "split_ids.json").write_text("{}", encoding="utf-8")
    assert collect_compound_split_artifact_warnings(root) == []


def test_docking_asset_warnings_present(tmp_path: Path) -> None:
    root = tmp_path
    ext = root / "data" / "external"
    ext.mkdir(parents=True)
    f1 = ext / "r1.pdbqt"
    f1.write_text("x", encoding="utf-8")
    mdir = root / "models"
    mdir.mkdir(parents=True)
    mp = mdir / "m.pkl"
    mp.write_bytes(b"\0")
    cfg = OmegaConf.create(
        {
            "docking": {
                "top1_complex": {"prepared_receptor": str(f1.relative_to(root))},
                "top2a_complex": {},
                "rescoring": {"use_ml_rescore": True, "ml_rescore_model": str(mp.relative_to(root))},
            }
        }
    )
    assert collect_docking_asset_warnings(root, cfg) == []
