# Validation and robustness checks

This directory contains scripts and saved outputs used to assess the data filters, model predictions and robustness of the research findings.

The scripts are intended to be run from the repository root after the processed dataset, reaction-model predictions and other required inputs have been placed in their documented locations. Some scripts depend on saved outputs from earlier validation steps; consult the script constants and output filenames before running an individual check.

- `Support_check.py` and `Relevance_check.py`: manual checks of the support and relevance filters.
- `Model_by_period.py`: model performance by period.
- `Serious_checks.py`: event, tone, weighting, attention/tone, upvote and model-correction checks.
- `Composition_check.py`: sensitivity to subreddit composition.
- `Table4_weights.py`: weighting sensitivity for the country comparison.
- `Aid_vs_tone.py`: supplementary comparison of Reddit tone with military-aid figures.
- `Story_numbers.py`: supporting calculations for figures and report text.
- `results/`: saved outputs from these checks, including intermediate samples and keys needed to interpret the manual validation files.
