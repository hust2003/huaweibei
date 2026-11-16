# Robust Multimodal Sentiment Analysis under Structured Local Missingness

**Working manuscript, 15 November 2026. Not submission-ready.** The final method, contribution statements, and test results are not frozen. Equations below document the current regression reference model; a revised model must be described under a distinct version. The competition report supplies the project background, rather than the organization of this manuscript.

## Abstract

Purpose / Methods / Results / Conclusion: to be completed after the method and final evaluation protocol are frozen. No test-performance or state-of-the-art claim is currently supported.

## 1 Introduction

Multimodal sentiment analysis combines language, acoustic behavior, and visual expressions to estimate the polarity and intensity of expressed sentiment. Incomplete evidence complicates this process. A modality can remain available for most of an utterance while a contiguous interval, several disjoint intervals, or a temporally overlapping interval across modalities becomes unobservable. Such inputs differ from both complete-modality inputs and settings in which an entire stream is absent.

The fraction of missing positions alone does not fully describe this setting. Two masks with an identical missing fraction can leave different temporal neighborhoods and cross-modal evidence available for reconstruction. A synchronous gap is particularly restrictive: a completion rule that conditions only on other modalities at the same position receives no observed source signal inside the gap. This motivates evaluating what information a completion mechanism can actually use, alongside its downstream prediction accuracy.

Reconstruction methods, including [TFR-Net](https://doi.org/10.1145/3474085.3475585) and [EMT-DLFR](https://arxiv.org/abs/2208.07589), already study incomplete multimodal evidence. Recent methods also employ probabilistic completion, reliability estimation, and expert fusion. [EASE](https://aclanthology.org/2026.findings-acl.260/) combines probabilistic imputation with uncertainty-adaptive alignment and predictive consistency. [QA-MoE](https://arxiv.org/abs/2604.05704) and [TAME](https://arxiv.org/abs/2610.27571) explicitly connect reliability estimates to expert aggregation, although the estimated quantities and architectural assumptions differ. Consequently, the co-occurrence of reconstruction, uncertainty, and experts does not establish a new contribution.

This project investigates whether a precisely specified completion condition and a modality-composition fusion rule provide useful information under structured local missingness. The evaluation separates absolute prediction performance from degradation relative to clean input, and tests reconstruction uncertainty separately from final sentiment prediction. Final contributions will be stated only after controlled comparisons establish the corresponding effects.

## 2 Related Work

The final section will distinguish general multimodal fusion, representation restoration under missing evidence, probabilistic reconstruction and reliability estimation, and expert aggregation. Priority sources and implementation status are recorded in `research/MULTIMEDIA_SYSTEMS_PUBLICATION_BLUEPRINT.md` and `research/RELATED_WORK_AND_BASELINE_AUDIT.md`. Method descriptions must follow the primary papers; code adapted to a shared protocol must be labeled separately from native-protocol reproduction.

## 3 Problem Formulation

Let the modalities be \(\mathcal M=\{T,A,V\}\). In the aligned reference setting, an utterance has \(L\) shared sequence positions. The Boolean content mask \(C_t\) excludes padding and special text tokens; the text encoder retains its separate attention mask. Let \(O^m_t\) identify an originally observed content position and \(R^m_t\) identify a requested artificial removal. The resulting observation and reconstruction-supervision masks are

\[
M^m_t=C_t O^m_t(1-R^m_t),\qquad
S^m_t=C_t O^m_t R^m_t.
\]

This distinction prevents naturally unavailable values from becoming artificial reconstruction targets. The requested fraction, fraction of originally observed positions newly removed, and final unobserved fraction are recorded separately. Masks are generated only on content positions, using floor rounding. A requested zero fraction leaves the input unchanged.

![Structured input missingness illustration](figures/figure01_missing_geometry.svg)

Figure 1 (working asset). Identical requested missing fractions can produce different temporal and cross-modal observation structures. Source sample, masks, and generation metadata accompany the SVG/PDF/PNG files; this illustration reports no model performance.

The target is a continuous sentiment intensity \(y\). MOSI and MOSEI use the range \([-3,3]\). Binary sentiment metrics are derived from the regression output with explicitly stated treatment of zero-valued labels. Chinese and non-aligned inputs require their own specified interface and output range; they are not implicitly supported by the aligned reference equations.

## 4 Current Reference Architecture

### 4.1 Encoding and conditional completion

An original pretrained language encoder and modality-specific projections produce a shared hidden dimension. Modality encoders attend to observed content positions. In the current pointwise reference, a target-modality completion network receives the other two encoded modalities multiplied by their observation masks at the same position:

\[
(\mu^m_t,\ell^m_t)
=G_m([M^a_t h^a_t;M^b_t h^b_t]),\quad\{a,b\}=\mathcal M\setminus\{m\}.
\]

The diagonal variance is \(\exp(\ell^m_t)\), with the log-variance clipped for numerical stability. Observed representations are retained, while missing representations are replaced by their conditional means. A synchronous three-modality gap sets both pointwise conditioning vectors to zero. The resulting constant completion is an identified limitation of this reference, rather than evidence of successful context reconstruction.

### 4.2 Expert fusion and the meaning of uncertainty

Seven experts process completed modality representations in the combinations T, A, V, TA, TV, AV, and TAV. A sample-level router receives pooled representations, observed fractions, and mean predicted reconstruction variance over missing content positions. All experts participate in dense softmax fusion. A shared fused representation also enters through a residual path.

Because a completed representation may depend on other modalities, expert names indicate combinations of completed representations; they do not imply independence from all other raw modalities. Likewise, the variance estimates describe the reconstruction model. They are not automatically calibrated sentiment probabilities, epistemic uncertainty, or causal attributions.

### 4.3 Regression development objective

The current common-backbone regression protocol uses

\[
\mathcal L=0.35\mathcal L_{\mathrm{clean}}
+\mathcal L_{\mathrm{corrupt}}
+0.25\mathcal L_{\mathrm{cons}}
+0.30\mathcal L_{\mathrm{imp}}.
\]

The supervised losses are SmoothL1 losses. Consistency combines regression MSE and a weighted embedding MSE to the stopped clean branch. Reconstruction is supervised only where \(S^m_t=1\), against stopped clean-branch representations, using the diagonal Gaussian negative log-likelihood. Stopping gradients does not make the target encoder a fixed teacher. Plain text-only and late-fusion controls receive the same paired supervised samples without adding this method's reconstruction or consistency losses.

## 5 Experimental Setup

The development datasets, immutable source hashes, official splits, feature dimensions, and model artifacts are recorded under `result/`. The new shared English backbone is BERT-base with all encoder layers trainable. This cohort is distinct from the earlier BERT-large joint-head development experiments. Model selection uses clean validation MAE; the test sets remain sealed during development.

Training masks depend on sample ID, epoch, mask seed, and recipe, independently of model and batching. Actual requested masks are saved per epoch. Evaluation compares the same masks across methods, separates training-seed variation from mask variation, and reports both absolute performance and clean-relative degradation. Method-specific author-recommended hyperparameters and native auxiliary losses are documented when adapting external baselines.

## 6 Results and Analysis

Final test tables and claims are pending. Validation diagnostics, including unfavorable findings, are retained as development evidence. In particular, the earlier pointwise model showed weak fixed-weight sensitivity to variance inputs and did not establish consistent benefits across training seeds. These observations motivate controlled method development; they are not final benchmark rankings.

### 6.1 Development evidence and model selection boundaries

The common-backbone MOSI validation comparison covers three training seeds per model and 127 fixed input conditions (clean plus 126 corrupted conditions). Averaged over the corrupted conditions, observed-pooling late fusion obtains Nonzero Acc-2 of 82.808 ± 0.701% and MAE of 0.8318 ± 0.0038. The pointwise-completion/expert reference obtains 81.533 ± 0.712% and 0.8391 ± 0.0029, respectively. Values after ± are sample standard deviations across training seeds. Thus, this reference does not establish an absolute performance advantage over simple fusion. The paired corrupted-minus-clean accuracy contrast is mildly favorable to the reference (0.731 ± 0.283 percentage points), but this does not override its lower absolute accuracy or establish an uncertainty-specific effect.

These results are development evidence, not the final test table. The audit recomputes 261,747 sample-condition predictions and verifies identical requested training masks, by sample and bit, over the first 22 common training epochs. A separate observed-context completion version is being compared with matched information-removal, MSE/NLL, and variance-routing controls. No result from that version is assumed here. External-baseline tuning, cross-dataset comparisons, mask replication and the final protocol freeze remain necessary.

![Development comparison; validation only](figures/development_foundation_robustness.svg)

Development figure. Mean performance across seven missing-modality patterns, shown separately for three missingness mechanisms. Shading denotes one standard deviation across three training seeds. Requested missing fractions use floor rounding. The complete source audit and per-seed tables accompany the figure in `paper/tables/development_foundation_*`; this asset must be replaced or explicitly retained as validation analysis in the final manuscript.

## 7 Limitations and Conclusion

To be finalized from measured evidence. Scope must distinguish synthetic feature removal from natural sensor faults, aligned inputs from non-aligned inputs, and reconstruction uncertainty from predictive uncertainty. No real-time, sparse-computation, calibrated-confidence, or state-of-the-art claim is made in this draft.

## Statements and Declarations

Author contributions, funding, competing interests, data/code availability, the relationship to the competition report, and the actual use of AI tools will be completed with verifiable author information and the journal's current requirements before submission.
