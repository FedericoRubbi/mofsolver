# Results

Per-candidate results for both datasets: 200 targets with 10 slots per method and stage. The stages are `raw`, `relaxed`, `refined` (refined against the pattern
with weight 0.03) and `refined_strong` (weight 1).

Fair-MOF is private, and its results are restricted to numerical values. `target` is an anonymous index from 0 to 199 that does not correspond to a position in any
file. Formulas are omitted. The connectivity hash is replaced by a label defined within one target only (0 denotes the deposited connectivity). Energies are
given relative to the relaxed deposited structure. The tables computed from these files are those of the thesis.

| File | Row | Content |
|---|---|---|
| `scores/<dataset>_test/<method>__<stage>.jsonl.gz` | slot | all criteria except stability and uniqueness (`evaluation/metrics/candidate_score.py`) |
| `scores/<dataset>_test/<method>__<stage>.unique.jsonl.gz` | target | groups of mutually matching candidates |
| `scores/<dataset>_test/<method>__<stage>.topo.jsonl.gz` | slot | canonical hash of the coarse bond graph, reduced formula, novelty |
| `energy/<dataset>_test/<method>__<stage>.jsonl.gz` | slot | uMOF-MH energies (eV/atom; relative for Fair-MOF) before and after relaxation in the fixed cell |
| `tables/hmof_test.json` | - | rates of the thesis tables on hMOF-100, computed from the files above |
| `tables/fairmof_test.json` | - | rates of the thesis tables on Fair-MOF, computed from the files above |

A slot is identified by (`target`, `k`). On hMOF-100, `target` is the position in the test split; names and sizes are listed in
`panels/hmof_test_targets.csv`.
