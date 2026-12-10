# scTab: Cross-Tissue Single-Cell Annotation Reproduction

## Project Overview

This project presents a partial computational reproduction
of scTab, a deep learning framework for automated cell-type
annotation across human tissues using single-cell RNA
sequencing (scRNA-seq) data.

The analysis was conducted as part of TRGN 599: AI for
Biomedical Data Science and Translation at the University
of Southern California.

The objective was to independently evaluate the published
classification performance using the authors' original
pretrained model, publicly released data, and
ontology-aware evaluation methodology.

## Research Question

To what extent can the published classification performance
of scTab be reproduced using a pretrained checkpoint and
a reduced subset of the original test dataset?

## Original Publication

Fischer et al. (2024). scTab: Scaling cross-tissue
single-cell annotation models. Nature Communications.

https://doi.org/10.1038/s41467-024-51059-5

Original source code:
https://github.com/theislab/scTab

Official research resources:
https://pklab.med.harvard.edu/felix/

## Technologies

- Python 3.8.10
- PyTorch 1.14.0a0
- Lightning 2.0.2
- CUDA 11.8
- PyArrow
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Apptainer
- Slurm
- USC Center for Advanced Research Computing (CARC)
- NVIDIA A40 GPU

## Dataset

The experiment used the authors' publicly released minimal
benchmark dataset.

| Dataset characteristic | Value |
|---|---:|
| Test cells | 32,768 |
| Gene expression features | 19,331 |
| Observed reference cell types | 162 |
| Model cell-type classes | 164 |
| Inference batch size | 256 |
| Random seed | 42 |

The original normalized gene expression values and cell-type
hierarchy were preserved throughout the analysis.

## Methodology

1. Acquire the original benchmark dataset and pretrained
   model checkpoints.
2. Load the original scTab checkpoint corresponding to
   run 4 of the authors' released models.
3. Read test expression matrices using PyArrow.
4. Perform direct GPU inference using the original scTab
   prediction function.
5. Verify prediction counts and reference-label ordering.
6. Apply the authors' cell ontology correction function.
7. Calculate macro F1, weighted F1, and accuracy.
8. Compare the reproduced macro F1 with the published
   benchmark in Figure 1c.

No model retraining was performed.

## Results

| Metric | Result |
|---|---:|
| Published macro F1 | 0.829500 |
| Reproduced hierarchical macro F1 | 0.824747 |
| Strict macro F1 | 0.803042 |
| Hierarchy-adjusted weighted F1 | 0.910245 |
| Hierarchy-adjusted accuracy | 0.909607 |
| Difference from published benchmark | -0.4753 percentage points |
| Ontology-adjusted predictions | 682 |
| Reproduction script runtime | 11.72 seconds |

![scTab reproduction results](figures/sctab_reproduction.png)

The reproduced macro F1-score was within approximately
0.48 percentage points of the published benchmark.

The ontology-aware evaluation increased macro F1 by
approximately 2.17 percentage points relative to strict
label matching.

## Computational Troubleshooting

Several reproducibility challenges were encountered during
implementation:

- Automated resource downloads returned HTML security pages
  instead of the expected archives.
- GPU scheduling delays required changes to Slurm allocation.
- Python module discovery initially prevented access to
  the original scTab implementation.
- CUDA initialization required prioritizing host NVIDIA
  driver libraries.
- The original Merlin-based prediction pipeline encountered
  a segmentation fault.

These issues were addressed through browser-based resource
acquisition, explicit Python module paths, GPU library
configuration, and a direct PyArrow/PyTorch inference
pipeline.

The final workflow retained the original model architecture,
pretrained weights, expression data, and evaluation logic.

## Scientific Limitations

The partial reproduction evaluates one pretrained checkpoint
on a reduced test dataset, whereas the published benchmark
summarizes multiple model runs on a larger test dataset.

Additionally, ontology-aware evaluation can accept more
specific predictions than the reference annotation without
independently validating that additional specificity.

Donor-level holdout reduces donor overlap between training
and testing, but does not establish generalization to
entirely independent studies or clinical populations.

Therefore, the findings support partial computational
reproducibility rather than exact replication or clinical
validation.

## Repository Structure

- scripts/ - Inference, CUDA diagnostics, Slurm execution,
  and visualization scripts.
- environment/ - Dependency specifications and original
  source-code commit.
- results/ - Experimental metrics, classification reports,
  and predictions.
- figures/ - Reproduction visualizations.

## Reproduction Instructions

Download the original minimal dataset, model checkpoints,
and Merlin container from the official resource page.

Clone the authors' implementation into references/scTab
and check out the following commit:

5ede7f2ba1f9618b86924f2ff587931de18f4ada

Expected resource locations:

    data/merlin_cxg_2023_05_15_sf-log1p_minimal/
    models/scTab-checkpoints/
    environment/merlin-2302.sqsh
    references/scTab/

Run the following commands from the repository root:

    mkdir -p logs
    sbatch --account=YOUR_HPC_ACCOUNT scripts/run_sctab.sh

The Slurm partition, GPU type, and resource allocation
may require modification for other computing environments.

The visualization can be regenerated from the included
results using Python with Matplotlib installed:

    python scripts/plot_results.py

Large datasets, pretrained checkpoints, and container
images are not redistributed through this repository.

The distributed execution script has been adapted to remove
personal HPC paths and account identifiers. The original
successful execution and its logs are retained separately.

## Acknowledgments

This project builds upon the original work and publicly
released implementation of Fischer et al. (2024).

Computational resources were provided by the University
of Southern California Center for Advanced Research
Computing.

AI-assisted programming and troubleshooting were used
during workflow development. Experimental results were
generated through actual execution on USC CARC.
