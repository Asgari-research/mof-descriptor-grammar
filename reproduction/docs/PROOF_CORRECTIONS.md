# D6TA06884G — co-author comment closure, 3 December 2026

Use this addendum with the earlier comprehensive M-01–M-52 correction register. This supersedes overlapping earlier recommendations. The source available for location anchors is the RSC layout PDF, not Hosein's current edited Proof Central text. Skip any changes already applied; do not overwrite newer author-approved text unnecessarily. Printed pages are PDF page minus five.

## A. Methodology and numerical provenance

### A1 — abstract, printed p. 1, lines 18–21 (only if not already updated)
Find the sentence beginning “The descriptor family explains 17.5% ...”. Replace:

In the historical benchmark, descriptor family accounts for 17.5% of the sum of the displayed Type-II sums of squares, including the residual, for root-mean-square error (RMSE) normalised by the mean benchmark RMSE for each target, compared with 21.2% for model choice. In the updated benchmark, model rankings vary across contexts (mean Kendall's τ_b = 0.629), and descriptor-ranking correlations can be undefined under tie-aware treatment.

### A2 — §2.2–2.3, printed p. 3 (insert once after the benchmark dimensions)
The updated score grid combines 6,000 historical D1–D5 score records with 1,200 corrected D6 score records obtained using training-partition-specific feature selection. The historical six-family variance-decomposition and cross-family screening summaries are retained as separate descriptive evidence and were not regenerated from the corrected D6 predictions.

### A3 — §2.4, printed p. 4, left column, replace ranking/variance sentences around lines 18–25
Ranking stability is calculated using Kendall's τ_b directly on aligned raw RMSE score vectors from the updated grid, rather than distinct ordinal positions assigned after sorting. In the descriptor-ranking comparisons, vectors with an absolute range below 10⁻¹² are treated as constant; undefined correlations are retained as missing, not zero. The historical aggregate benchmark variance decomposition uses Type-II ANOVA-style associations on RMSE normalised by the mean benchmark RMSE for each target. Specifically, each RMSE score is divided by the arithmetic mean RMSE across the score records for the corresponding target within the relevant benchmark grid, not by mean simulated uptake. The analogous mean-normalised MAE uses the target-specific mean benchmark MAE. These associations are descriptive, not causal attributions. The separate marginal group-mean decomposition in Fig. S10 is nonadditive and is not an equivalent Type-II partition.

Keep the original Kendall citation and surrounding finite-cohort/seed/candidate-subset caveats. Ensure any prior metric definition edits remain.

### A4 — §3.2, printed p. 5, left column
The D5/RandomForest combination achieves the lowest mean RMSE among the tested pipelines for each of the four adsorption targets (Table S4).

For the 0.755 statistic: “a historical top-5% predicted-versus-oracle Jaccard overlap of 0.755 (Table S4)”. The oracle is ranked by simulated benchmark uptake, not experimental uptake. The D5 performance scores remain unchanged. The last paragraph referring to Table 3 can be clarified: “Table 3 summarises the practical diagnostics from the historical and updated benchmark analyses, as identified in the table.” Do not insert variance shares into §3.2 if they are absent there.

### A5 — §3.3, printed p. 5, right column, replace opening paragraph down to sentence ending “100%.”
Fig. 3 reports a historical Type-II decomposition of benchmark RMSE scores normalised by the mean benchmark RMSE for each adsorption target. Descriptor family accounts for 17.5% of the sum of the displayed Type-II sums of squares, including the residual, compared with 21.2% for model choice. The descriptor-family × model interaction accounts for 2.8%, and split definition accounts for 2.5%. These associations depend on the finite simulated dataset, scoring metric and model specification; they are neither universal constants nor causal contributions. The residual accounts for approximately 56%. The fractions sum to 100% (up to rounding) by construction and must not be interpreted as additive causal contributions.

Keep the following paragraph/robustness discussion (with historical provenance where appropriate). Fig. S10's marginal ratios are nonadditive; do not conflate them with Fig. 3.

### A6 — §3.3, printed p. 8, left column, replace paragraph starting “The apparently zero target component ...”
The near-zero target component in the historical primary decomposition follows from the normalisation: dividing each RMSE by the mean benchmark RMSE for its corresponding target sets the mean normalised score to one for every target. The four adsorption labels remain physically distinct: Table S1 and Fig. S2 show mean uptake values ranging from 0.161 mmol g⁻¹ for CO₂ at 0.015 bar to 15.746 mmol g⁻¹ for CH₄ at 65 bar. This statistical control does not imply equal predictive difficulty or identical error distributions across adsorption targets.

### A7 — §3.4, printed p. 8, right column, replace sentence(s) starting “The mean Kendall ...”
In the updated score grid, the mean Kendall's τ_b of model rankings across descriptor families is 0.629, with a median of 0.689. All 1,800 model-ranking correlations are defined. Of the 5,400 descriptor-ranking comparisons across models, 1,080 are undefined under the stated constant-vector convention and are retained as missing; the remaining 4,320 correlations are defined. The tie-aware results may differ from the legacy ordinal-ranking results. Extended Kendall matrices in Figs. S11 and S12 identify where these instabilities occur.

### A8 — §3.5, printed p. 9, left column, replace from “Fig. 5 shows ...” to “... 0.312 (Table 3).”
In the historical cross-pipeline screening records, Fig. 5A and B summarise shortlist overlap when the descriptor family or the model class is varied, respectively. At top 5%, same-model/different-descriptor comparisons have a mean Jaccard overlap of 0.472, while same-descriptor/different-model comparisons have a mean overlap of 0.452. The underlying records additionally include comparisons in which both the descriptor and model differ; the mean top-1% overlap for these comparisons is 0.163. Across all historical cross-pipeline comparisons and shortlist fractions (1%, 5% and 10%), the mean Jaccard overlap is 0.312 (Table 3).

Keep subsequent D6 stable-ID discussion and distinguish it from historical overlap. 0.312 is not oracle overlap; historical mean oracle top-5% = 0.291.

### A9 — §3.6, printed p. 9, right column
Replace “mean RMSE improvement of 0.082” with “mean RMSE improvement of 0.082 mmol g⁻¹”.

### A10 — Tables 3 and 4, printed pp. 7 and 12
Table 3: relabel 17.5%, 21.2%, 2.8% as historical Type-II descriptor, model and descriptor × model fractions; relabel 0.312 as “Mean historical cross-pipeline Jaccard overlap across pairwise comparisons and shortlist fractions (1%, 5% and 10%)”. Caption addition: “The variance-decomposition fractions and cross-pipeline overlap are historical benchmark summaries, whereas ranking and RMSE winner statistics use the updated score grid.” Retain 76.9% and 68.3% with 554/720 and 819/1,200 denominators.
Table 4: same historical Type-II provenance for fractions; label 0.291 “Historical mean predicted-versus-oracle top-5% Jaccard”; replace “Largest mean descriptor contrast” with “Largest mean positive descriptor contrast”, and “0.082 RMSE gain” with “0.082 mmol g⁻¹ RMSE gain”. No numerical replacement.

## B. Figures

### B1 — Figure 1, p. 5 and §3.1 p. 4
Use latest `JMCA_Figure1_TikZ_Visual_V2_600dpi.tif`. Contains all four target labels and correct parallel audit branches. Replace first two paragraphs of §3.1, from “Fig. 1 introduces ...” through “... screening endpoint.”:

Fig. 1 introduces the central move of the paper. The representation-centric audit begins with a curated ARC-MOF-derived adsorption benchmark and jointly varies descriptor family, model class, adsorption target, split definition and random seed. The resulting held-out performance matrices provide the conventional basis for comparing predictive accuracy across models and representations.

Rather than treating the final error table as the end of the analysis, we treat benchmark conclusions themselves as data. The audit examines ranking stability, descriptor sensitivity and candidate identity as complementary reliability questions, using the corresponding performance, prediction and shortlist records. These diagnostics collectively inform chemically auditable conclusions by distinguishing representation-stable findings from representation-fragile discovery claims. The aim is therefore not only to ask whether a model predicts uptake accurately on average, but also whether the same scientific conclusion survives a defensible change in representation, model class, validation axis or screening endpoint.

Retain third paragraph. Caption:

Fig. 1 Representation-centric audit design. The workflow comprises (1) a curated ARC-MOF-derived adsorption benchmark, (2) a jointly varied benchmark design spanning six descriptor families, ten learners, four simulated-uptake targets and six validation strategies with five fixed seeds each, and (3) held-out performance summaries comprising 7,200 score records, together with available prediction and shortlist records. Ranking stability (4A), descriptor sensitivity (4B) and candidate identity (4C) are complementary audit dimensions using the corresponding historical or updated source-specific evidence. These diagnostics inform (5) chemically auditable conclusions that distinguish representation-stable findings from representation-fragile discovery claims. Arrows indicate conceptual evidence flow rather than causal relationships; the miniature schematics are illustrative and do not represent numerical benchmark results.

Production comment: “Please replace Fig. 1 with the attached revised artwork, use maximum practicable double-column width, preserve aspect ratio and allow sufficient vertical space for the complete figure and caption. Please apply the accompanying revised caption and §3.1 text.”

### B2 — Figure 2, p. 6, Q4
Fig. 2 Descriptor-family × model performance matrix for RMSE normalised by the mean benchmark RMSE for each target, using the updated score grid. Panels show (A) CO₂ at 0.015 bar, (B) CO₂ at 0.15 bar, (C) CH₄ at 5.8 bar and (D) CH₄ at 65 bar. Rows represent descriptor families and columns represent models. Values are averaged across the 30 split/seed contexts; lower values indicate lower error. Red outlines identify the best-performing displayed configuration in each panel. Colours saturate outside the displayed scale (0.4–1.6), whereas numerical annotations retain the rounded, unclipped values. The matrix shows that predictive accuracy is jointly structured by adsorption regime, descriptor family and estimator class rather than by a universal algorithm ranking.

Retain artwork: 23/240 exact cells lie outside the limits, actual range 0.363850–2.605717. The printed labels are not clipped.

### B3 — Figure 3, p. 7
Fig. 3 Historical variance decomposition and metric robustness. (A) Type-II ANOVA-style decomposition of RMSE normalised by the mean benchmark RMSE for each adsorption target. Fractions are calculated relative to the sum of the displayed Type-II sums of squares, including the residual. (B) Alternative historical score normalisations; mean-based normalisation uses the corresponding mean benchmark error for each target rather than mean simulated uptake. Colours saturate beyond the displayed range; numerical labels retain the rounded, unclipped values. Representation and model terms remain detectable under mean- and standard-deviation-based scaling, whereas IQR- and MAD-based scaling emphasise target and split effects. The separate marginal decomposition in Fig. S10 is not an equivalent Type-II partition.

### B4 — Figure 4, p. 8
Fig. 4 Ranking stability and RMSE winner frequencies in the updated score grid. Panels show (A) tie-aware Kendall's τ_b model-ranking correlations across descriptor families, (B) tie-aware descriptor-ranking correlations across model classes, (C) RMSE-based model win frequency and (D) RMSE-based descriptor-family win frequency. Histograms exclude undefined correlations rather than assigning them zero values (1,080 of 5,400 descriptor-ranking comparisons; all 1,800 model-ranking comparisons are defined). Win frequencies use 720 descriptor-conditioned model contests and 1,200 model-conditioned descriptor contests, with deterministic lexical tie-breaking for winner identities. These are descriptive benchmark diagnostics, conditional on the representation and validation context.

### B5 — Figure 5, p. 10
Fig. 5 Historical screening consequences of representation and model choice under the recorded cross-family ranking convention. Panels show (A) cross-pipeline top-k Jaccard overlap when the descriptor family changes at a fixed model, (B) cross-pipeline top-k Jaccard overlap when the model changes at a fixed descriptor family, (C) top-5% enrichment as a function of RMSE (mmol g⁻¹), and (D) descriptor-level top-5% maximum-uptake regret (mmol g⁻¹). The target-colour legend in (B) also applies to (A) and (C). All panels use historical six-family screening records and are distinct from the corrected D6 stable-ID candidate-level analysis. Candidate identity is representation-sensitive and should be reported as a screening endpoint rather than inferred from average error alone.

Retain artwork. No new legend needed if caption is updated.

### B6 — Figure 6, p. 11, Q5
Fig. 6 Descriptor–model interaction atlas using the updated score grid. Panels show (A) full geometry versus compact geometry (D2 versus D1), (B) compact geometry plus topology versus compact geometry (D4 versus D1), (C) full geometry plus topology versus full geometry (D5 versus D2), and (D) redundancy-reduced geometry versus full geometry (D6 versus D2). Each cell represents the mean RMSE improvement (baseline RMSE minus new-representation RMSE; mmol g⁻¹) across matched split/seed contexts. Positive values indicate lower RMSE for the new representation, whereas negative values indicate higher RMSE. Colours saturate outside the displayed scale, whereas numerical labels retain the rounded, unclipped values. These contrasts are descriptive and should not be interpreted as controlled causal feature ablations or as evidence isolating a molecular mechanism.

### B7 — Figure 7, p. 13, Q6
Retain previously supplied column-flow TIFF, revised caption and dedicated full-page request. Use only latest artwork. Do not claim original CIF independently validated.

## C. Data availability and supporting information

Before a corrected release is public and independently accessible, use the following qualified wording in §2.1 / Data availability, p. 14 (retain ARC-MOF and SI DOI, processed archive path, auxiliary data requirement):

The released historical benchmarking workflow takes the processed table as its defined analysis input and does not provide an end-to-end reconstruction of that table from the original deposition. Exact reproduction of the grouped validation axes requires the ARC-MOF cluster-annotation tables identified in the repository documentation. The historical public script alone is insufficient to reproduce the corrected fold-local D6 analyses and final tie-aware ranking and figure displays, which additionally require the corresponding versioned correction and analysis scripts and archived source tables.

After approval and actual public release, name and link the immutable release version and specify its exact contents/limitations. Do not claim full candidate-level or raw-to-clean reconstruction from the score-level review bundle. Apply corresponding language to §2.1 and SI §12. Answer Q7/Q9 accordingly.

Use the newly compiled SI provenance V3 (53 pages). It preserves all previous corrections to S10–S14 and Table S6, adds historical/updated provenance and precise Kendall convention in §§5–8, and clarifies §12 software scope. No numeric changes. This version intentionally does not claim that the revised code is already public. If a release is approved before publication, update §12 with the verified link and recompile again.

## D. GitHub citation and release

Correct `preferred-citation.authors` to Hosein Alimardani, Shayan Abaei, Fatemeh Masoudi, Mehrdad Asgari, in that order. Use the supplied `CITATION.cff` candidate. The existing top-level software author entries and `codemeta.json` record software authorship, not necessarily article authorship; do not remove contributors until the owner and all relevant contributors approve. The current public source remains untouched. Prepare a reviewed branch/PR, link historical commit, include corrected D6 payload and tested score-level reproducer, then add approved H2 selected-candidate and figure-source files and publish immutable version. Confirm all authors approve and RSC accepts any methodological clarification before final proof submission.
