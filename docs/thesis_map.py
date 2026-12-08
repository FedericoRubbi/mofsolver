# thesis_map.py
"""Thesis -> code. Writes docs/THESIS_MAP.md with line numbers; fails when a symbol does not exist
(tests/test_thesis_map.py runs it).

    python docs/thesis_map.py
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = "src/mofsolver/"
# (thesis place, what, [(file, symbol or None)])
MAP = [
    ("Chapter 5 - Problem Formulation and Evaluation", None),
    ("sec. Validity and Stability", "validity of a candidate", [(M + "evaluation/metrics/structure/validity.py", "Validity"), (M + "evaluation/metrics/structure/geometry_measurement.py", "GeometryMeasurement"), (M + "evaluation/metrics/structure/geometry_judgement.py", "judge")]),
    ("sec. Validity and Stability, eq. stability", "relaxed energies and the window", [(M + "assembly/relaxation/relaxed_energy.py", "RelaxedEnergy"), (M + "evaluation/metrics/rates/benchmark_rates.py", "BenchmarkRates")]),
    ("sec. Uniqueness, Novelty and the VSUN Rate", "geometric equivalence", [(M + "evaluation/metrics/structure/uniqueness.py", "UniquenessGroups"), (M + "evaluation/metrics/candidate_score.py", "CandidateScore")]),
    ("sec. Uniqueness, Novelty and the VSUN Rate", "connectivity equivalence", [(M + "evaluation/metrics/connectivity/certificates.py", "Certificates"), (M + "evaluation/metrics/rates/connectivity_rates.py", "ConnectivityRates")]),
    ("sec. Uniqueness, Novelty and the VSUN Rate, eq. vsun", "VSUN and VSUN+P", [(M + "evaluation/metrics/rates/benchmark_rates.py", "BenchmarkRates")]),
    ("sec. Agreement with the Pattern and with the Deposited Structure", "Rwp", [(M + "evaluation/metrics/structure/pattern_agreement.py", "pattern_agreement"), (M + "core/diffraction/powder_pattern.py", "PowderPattern")]),
    ("sec. Agreement with the Pattern and with the Deposited Structure", "connectivity and structure match", [(M + "evaluation/metrics/connectivity/connectivity_match.py", "ConnectivityMatch"), (M + "evaluation/metrics/structure/structure_match.py", "StructureMatch")]),
    ("sec. Agreement with the Pattern and with the Deposited Structure", "lattice criteria", [(M + "evaluation/metrics/lattice/lattice_criteria.py", "LatticeCriteria"), (M + "core/lattice/setting_search.py", "find_setting")]),
    ("Chapter 6 - Data", None),
    ("sec. hMOF-100", "conversion of the XtalNet release", [(M + "cli/data/hmof/convert.py", "main")]),
    ("sec. Pattern Simulation, app. Pattern Simulation", "profile of a record", [(M + "core/diffraction/powder_pattern.py", "PowderPattern")]),
    ("sec. Derived Representations and Evaluation Panels, Bond graphs", "bond perception", [(M + "core/crystal/bonds/distance_bond_rule.py", "DistanceBondRule"), (M + "core/crystal/bonds/metal_corrected_bond_rule.py", "MetalCorrectedBondRule"), (M + "core/crystal/periodic/quotient_graph.py", "QuotientGraph"), (M + "core/crystal/bonds/model_bonds.py", "ModelBondPerception")]),
    ("sec. Derived Representations and Evaluation Panels, Linkers and coarse graphs", "linker types and coarse rows", [(M + "core/crystal/fragments/ligand_decomposition.py", "LigandDecomposition"), (M + "core/representation/coarse/row.py", "CoarseRow"), (M + "core/chemistry/linkers/canonical_form.py", "CanonicalForm")]),
    ("sec. Derived Representations and Evaluation Panels, Benchmark panels", "selection of the panels", [(M + "cli/data/hmof/select_targets.py", "main")]),
    ("Chapter 7 - MOFSolver", None),
    ("sec. Representation, Donor candidates and channels", "candidates, channels", [(M + "core/chemistry/linkers/donor_candidates.py", "DonorCandidates"), (M + "core/representation/coarse/row.py", "CoarseRow")]),
    ("sec. Representation, Points", "points", [(M + "cli/features/build_points.py", None), (M + "assembly/placement/pose_fit.py", "reference_points")]),
    ("sec. Representation, Shifts from positions", "decomposition and expansion", [(M + "core/representation/decoration/deposited_reference.py", "DepositedReference"), (M + "core/representation/decoration/deposited_reference.py", "expand"), (M + "core/representation/decoration/ligand_translation.py", "ligand_translation"), (M + "core/crystal/periodic/quotient_graph.py", None)]),
    ("sec. Reflection Transformer", "encoder, decoder, model", [(M + "models/reflection_transformer/patch_encoder.py", "PatchEncoder"), (M + "models/reflection_transformer/list_decoder.py", "ListDecoder"), (M + "models/reflection_transformer/model.py", "ReflectionTransformer")]),
    ("sec. Reflection Transformer, Training with consistent augmentation", "perturbation, targets, loss", [(M + "models/reflection_transformer/training/cell_perturbation.py", "perturbed"), (M + "models/reflection_transformer/training/reflection_targets.py", "targets"), (M + "models/reflection_transformer/training/sequence_loss.py", "sequence_loss")]),
    ("sec. Reflection Transformer, From a list to a cell", "robust fit and crystal system", [(M + "core/lattice/indexing/list_cell_fit.py", "ListCellFit")]),
    ("sec. Conformer Linker Encoder", "linker branch and Cartesian-tensor transformer", [(M + "models/reflection_transformer/linker_branch.py", "LinkerBranch"), (M + "models/reflection_transformer/linker_encoders/tensor_transformer.py", "TensorTransformer")]),
    ("sec. Lattice DDPM", "diffusion over the cell, editing", [(M + "models/lattice_diffusion/lattice_ddpm.py", "LatticeDDPM"), (M + "models/lattice_diffusion/proposals/cell_editor.py", "CellEditor")]),
    ("sec. Indexing MDLM", "masked diffusion over indices, re-labelling", [(M + "models/lattice_diffusion/indexing_mdlm.py", "IndexingMDLM"), (M + "models/lattice_diffusion/proposals/relabelling_start.py", "RelabellingStart")]),
    ("sec. Refinement and Selection, eq. fom", "refinement, figure of merit, pool", [(M + "core/lattice/indexing/hard_refinement.py", "HardRefinement"), (M + "core/lattice/indexing/figure_of_merit.py", "figure_of_merit"), (M + "core/lattice/indexing/soft_refinement.py", "SoftRefinement"), (M + "core/lattice/indexing/candidate_pool.py", "CandidatePool")]),
    ("sec. Refinement and Selection, Cell setting", "conventional cell of the selected lattice", [(M + "core/lattice/indexing/cell_selection.py", "CellSelection"), (M + "cli/data/hmof/instances.py", "main")]),
    ("sec. Contrastive Linker Encoder", "branches, losses, pretraining", [(M + "models/linker_encoder/graph_encoder.py", "GraphEncoder"), (M + "models/linker_encoder/geometry_encoder.py", "GeometryEncoder"), (M + "models/linker_encoder/training/contrastive_objective.py", "ContrastiveObjective"), (M + "models/linker_encoder/training/trainer.py", "EncoderTraining")]),
    ("sec. Forward Processes, Connectivity", "absorbing diffusion", [(M + "models/topology/connectivity_diffusion.py", "corrupt"), (M + "models/topology/connectivity_diffusion.py", "derive_block_state")]),
    ("sec. Forward Processes, Placement, eq. coord_forward", "wrapped-normal diffusion", [(M + "models/nn/sigma_schedule.py", "SigmaSchedule"), (M + "models/nn/wrapped_normal.py", "d_log_wrapped_normal")]),
    ("sec. Denoiser", "graph transformer, channel decoder", [(M + "models/nn/graph_transformer/node_edge_block.py", "NodeEdgeBlock"), (M + "models/nn/equivariant/periodic_geometry.py", "PeriodicGeometry"), (M + "models/nn/equivariant/se3_norm.py", "SE3Norm"), (M + "models/topology/channel_decoder.py", "ChannelDecoder"), (M + "models/topology/topology_midi.py", "TopologyMiDi")]),
    ("sec. Training Objective, eq. joint_loss", "joint loss and training step", [(M + "core/representation/coarse/relabelling.py", "legal_permutations"), (M + "models/topology/training/midi_loss.py", "midi_loss"), (M + "models/topology/training/midi_block_cost.py", "block_cost"), (M + "models/topology/training/midi_step.py", "MidiStep")]),
    ("sec. Sampling", "joint and placement mode", [(M + "models/topology/sampling/midi_sampling.py", "sample_midi"), (M + "cli/predict/structure/sample_connectivity.py", "main"), (M + "cli/predict/structure/sample_placements.py", "main")]),
    ("sec. From Points to Atoms, Linker poses", "conformer fit", [(M + "assembly/placement/pose_fit.py", "fit_block")]),
    ("sec. From Points to Atoms, Geometric refinement, eq. refine", "objective, optimisation, hydrogens", [(M + "assembly/placement/placement_problem.py", "PlacementProblem"), (M + "assembly/placement/refinement_objective.py", "RefinementObjective"), (M + "assembly/placement/geometric_refinement.py", "place"), (M + "assembly/placement/hydrogen_regrowth.py", "regrow")]),
    ("sec. Restrained Relaxation", "connectivity restraint", [(M + "assembly/relaxation/connectivity_restraint.py", "ConnectivityRestraint"), (M + "assembly/relaxation/restrained_relaxation.py", "RestrainedRelaxation")]),
    ("sec. Ranking by Agreement with the Pattern", "profile scoring and candidate collection", [(M + "core/diffraction/powder_pattern.py", "PowderPattern"), (M + "evaluation/metrics/structure/pattern_agreement.py", "pattern_agreement"), (M + "cli/predict/structure/collect_candidates.py", "main")]),
    ("Chapter 8 - Experimental Setup", None),
    ("sec. Compared Methods", "wrappers; changes to released code in third_party/", [(M + "cli/baselines/xtalnet/run.py", None), (M + "cli/baselines/xrdsol/prepare.py", None), (M + "cli/baselines/xrd2mof/inputs.py", None), (M + "cli/baselines/decifer/init_checkpoint.py", None), (M + "cli/baselines/pxrdgen/run.py", None)]),
    ("sec. Sampling and Relaxation", "whole protocol of a method", [("scripts/hmof/06_sample.sh", None), ("scripts/07_evaluate.sh", None)]),
    ("sec. Pattern Refinement", "pattern term and refinement", [(M + "assembly/relaxation/pattern_term.py", "PXRDBias"), (M + "assembly/relaxation/pattern_refinement.py", "PatternRefinement")]),
    ("Chapter 9 - Results", None),
    ("tab. main_lattice, main_match, main_vsun, main_topo_un, refine, scaling, energy", "benchmark rates", [(M + "cli/report/thesis_tables.py", "main")]),
    ("tab. lattice_rows", "candidate sources of the lattice stage", [(M + "cli/report/lattice_sources.py", "main")]),
    ("tab. rt_field_accuracy", "teacher-forced reflection field accuracy", [(M + "cli/evaluate/reflection_transformer.py", "main")]),
    ("tab. ablation_grid", "joint against sequential generation", [(M + "cli/report/ablation_table.py", "main"), (M + "cli/train/sequential_model.py", "main")]),
    ("sec. Main Results, Cells, Patterns and Deposited Structures", "deposited atoms in the selected cells", [("scripts/python/diagnostics/cell_ceiling.py", "main")]),
    ("Appendix B - The Evaluator", None),
    ("tab. evaluator", "thresholds", [(M + "evaluation/metrics/structure/validity_thresholds.json", None)]),
    ("sec. Uniqueness, Novelty and Match Rates, Coarse bond graph", "coarse graph and its hash", [(M + "evaluation/metrics/connectivity/coarse_bond_graph.py", "CoarseBondGraph"), (M + "core/graphs/coloured_graph.py", "ColouredGraph")]),
    ("Appendix C - Model and Training Details", None),
    ("sec. Hyperparameters and Training Schedules, Reflection Transformer", "training", [(M + "models/reflection_transformer/training/trainer.py", "TransformerTrainer"), ("scripts/hmof/05_lattice.sh", None)]),
    ("sec. Hyperparameters and Training Schedules, Lattice DDPM and Indexing MDLM", "canonical targets, augmentation, error model, training", [(M + "core/representation/reflections/canonical_index.py", "CanonicalIndex"), (M + "models/lattice_diffusion/training/training_batches.py", "jitter_metric"), (M + "models/lattice_diffusion/list_error_model.py", "ListErrorModel"), (M + "models/lattice_diffusion/training/trainer.py", "DiffusionTrainer")]),
    ("sec. Hyperparameters and Training Schedules, Contrastive Linker Encoder", "training", [("scripts/hmof/03_train_linker_encoder.sh", None)]),
    ("sec. Hyperparameters and Training Schedules, Topology MiDi", "training and placement sampler", [(M + "cli/train/topology_midi.py", "main"), ("scripts/hmof/04_train_topology_midi.sh", None), ("configs/placement_sampler.json", None)]),
    ("sec. Geometric Refinement Constants", "bond windows, pair floors, restraints", [(M + "assembly/placement/bond_windows.py", None), (M + "assembly/placement/pair_floors.py", None), (M + "assembly/relaxation/connectivity_restraint.py", "ConnectivityRestraint")]),
]


def line(path_str: str, symbol: str | None) -> int | None:
    path = ROOT / path_str
    assert path.exists(), path_str
    if symbol is None:
        return None
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == symbol:
            return node.lineno
    raise AssertionError(f"{path_str}: no {symbol}")


def render() -> str:
    out = [
        "# Thesis map",
        "",
        "Correspondence between the thesis and the code. Generated by `python docs/thesis_map.py`, which reports missing symbols as errors and is part of the test suite.",
        "Section names are those of the thesis. For a permanent reference cite the release tag, for example",
        "`github.com/FedericoRubbi/mofsolver/blob/v2.0.0/src/mofsolver/models/topology/topology_midi.py`.",
        "",
    ]
    for entry in MAP:
        if entry[1] is None:
            out += ["", f"## {entry[0]}", "", "| thesis | what | code |", "|---|---|---|"]
            continue
        refs = []
        for file_path, symbol in entry[2]:
            lineno = line(file_path, symbol)
            short = file_path.replace(M, "")
            refs.append(f"[`{short}{':' + symbol if symbol else ''}`](../{file_path}{'#L' + str(lineno) if lineno else ''})")
        out.append(f"| {entry[0]} | {entry[1]} | {', '.join(refs)} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    text = render()
    target = ROOT / "docs/THESIS_MAP.md"
    if "--check" in sys.argv:
        assert target.read_text() == text, "docs/THESIS_MAP.md is out of date: run python docs/thesis_map.py"
    else:
        target.write_text(text)
    print("ok", sum(len(entry[2]) for entry in MAP if entry[1]), "references")
