# Dynamics of Discussions about Allied Countries, International Support for Ukraine, and Reactions to Russian Aggression on Reddit

This repository contains the code, analysis notebooks, validation scripts, intermediate results, figures, and reports for a study of how Reddit users discussed Ukraine, Russia, and international support for Ukraine.

The final report describes a behavioural study of approximately **7.8 million Reddit posts and comments** from 2019 and 2022. The analysis compares three periods:

- 2019;
- 2022, before 24 February;
- 2022, from 24 February onward.

The project focuses on changes in Reddit's attention to Ukraine and other countries, the tone of discussion, discussion of military support and weapons, and the relationship between attention and sentiment.

## Reports

- [Intermediate report — exploratory data analysis](reports/intermediate_report/3_12.pdf)
- [Final report — final research report](reports/final_report/4_12.pdf)
- [Final report figures](reports/final_report/figures/)
- [Final report HTML report](reports/final_report/report.html)

The reports are separate deliverables and are both retained in the repository.

## Data

### Reddit data

Reddit is the source of the posts and comments analysed in this project. The raw monthly Reddit archive files were downloaded through [Academic Torrents](https://academictorrents.com/), then parsed and filtered with the scripts in `src/data_parsing/`.

The raw `.zst` archives and the large processed dataset are not stored in this Git repository. The final processed dataset is shared separately:

**[Download the processed dataset (Google Drive)](https://drive.google.com/file/d/14pjAJBi9mvUPEnDtdSCYJPF38vRdKlmC/view?usp=sharing)**

The same dataset link is included in the research reports. Access depends on the Google Drive sharing permissions configured for the file.

The original collection configuration targeted eight subreddits:

- `ukraine`
- `ukrainianconflict`
- `ukrainewarreport`
- `worldnews`
- `europe`
- `nato`
- `geopolitics`
- `credibledefense`

The final dataset contains records from seven of these communities. There are no `ukrainewarreport` records in the final processed dataset. The working explanation is that no comments from that subreddit passed the filtering criteria; however, this could not be verified against the intermediate parser output, which is not included here. Therefore, the repository distinguishes the eight communities targeted during collection from the seven communities represented in the final dataset.

Place the downloaded processed file at:

```text
data/processed/reddit_ukraine_support.csv
```

The parsing pipeline expects the raw Reddit `.zst` files under `data/raw/reddit/`. Generated intermediate files belong under `data/intermediate/`.

### Supplementary data

The Reddit posts and comments are the primary data source for the study. The supplementary `validation/Aid_vs_tone.py` analysis also uses external military-aid figures from the Kiel Ukraine Support Tracker to compare aid with Reddit tone. This tracker is not a source of Reddit posts or comments.

## Repository structure

```text
war_discourse/
├── README.md
├── requirements.txt
│
├── src/
│   └── data_parsing/          # Reddit parsing, filtering, pair generation
│
├── model/
│   └── reaction_finetune_colab.ipynb
│                              # Reaction/sentiment model workflow in Google Colab
│
├── data/
│   ├── raw/                   # Raw Reddit .zst archives (not committed)
│   ├── intermediate/          # Generated intermediate files (not committed)
│   ├── processed/             # Final processed dataset (download separately)
│   └── reactions/             # Small reference and hand-labelled model data
│
├── analysis/
│   ├── eda_final.ipynb        # Main exploratory/final analysis notebook
│   └── eda_assets/            # Shared EDA functions, configuration, geography
│
├── validation/
│   ├── *.py                  # Data-quality and robustness checks
│   └── results/              # Saved validation and robustness outputs
│
├── reports/
│   ├── intermediate_report/            # Intermediate report
│   └── final_report/            # Final report, figures and figure data
│
└── archive/                   # Earlier notebooks, utilities and superseded checks
```

### Main components

| Path | Purpose |
|---|---|
| `src/data_parsing/parser_raw_data.py` | Parses monthly Reddit `.zst` archives into CSV files. |
| `src/data_parsing/filter_redit.py` | Filters parsed Reddit records and creates the main analysis dataset. |
| `src/data_parsing/build_pairs.py` | Builds text–target pairs and a manually labelled gold sample for the reaction model. |
| `src/data_parsing/build_all_pairs.py` | Builds the full set of text–target pairs for model inference. |
| `model/reaction_finetune_colab.ipynb` | Google Colab workflow for fine-tuning and applying the reaction model. |
| `src/data_parsing/add_reactions.py` | Merges model predictions back into the main dataset and creates summaries. |
| `analysis/eda_final.ipynb` | Main notebook for exploratory and substantive analysis. |
| `analysis/eda_assets/` | Reusable EDA functions, configuration, country metadata and PDF export helper. |
| `validation/` | Manual validation, model checks and statistical robustness analyses. |
| `reports/final_report/figure_data.py` | Prepares compact tables used to create the Final report figures. |
| `reports/final_report/build_figures.py` | Builds the report figures from the saved figure and validation tables. |

## Data and analysis pipeline

The project has several stages. Some can be skipped when the processed dataset and model predictions are already available. Run commands from the repository root.

1. **Download the raw Reddit archives.** Obtain the monthly `.zst` archive files from Academic Torrents and place them under `data/raw/reddit/`.
2. **Parse the archives.** Convert the raw archives into monthly CSV files:

   ```bash
   python src/data_parsing/parser_raw_data.py
   ```

3. **Filter the records.** Create `data/processed/reddit_ukraine_support.csv`:

   ```bash
   python src/data_parsing/filter_redit.py
   ```

4. **Prepare model data.** Create text–target pairs and the gold sample:

   ```bash
   python src/data_parsing/build_pairs.py
   ```

   `python src/data_parsing/build_all_pairs.py` creates the full inference set when needed. The `make_train_sample.py` and `make_train_sample2.py` scripts prepare additional training samples.

5. **Run the reaction model.** Open `model/reaction_finetune_colab.ipynb` in Google Colab. The notebook uses files stored in Google Drive, fine-tunes the model and generates predictions. Copy the required prediction file(s) back into `data/reactions/` before continuing.
6. **Merge predictions.** Add reaction predictions and summaries to the processed dataset:

   ```bash
   python src/data_parsing/add_reactions.py
   ```

7. **Run the analysis.** Open `analysis/eda_final.ipynb` in Jupyter, with the repository root as the working directory. Shared calculations and data preparation are implemented in `analysis/eda_assets/`.
8. **Validate the results.** Run the scripts in `validation/` as needed. They check the relevance and support filters, model performance, event-related changes, community composition, and sensitivity to weighting choices. Some checks require hand-labelled files or outputs from earlier checks.
9. **Rebuild the report figures.** First prepare the figure tables from the processed dataset, then build the figures:

   ```bash
   python reports/final_report/figure_data.py
   python reports/final_report/build_figures.py
   ```

   The second command uses the saved figure tables and validation outputs; it does not need to reload the full Reddit dataset.

The repository includes saved figure tables, validation outputs and rendered figures so readers can inspect the reported results without rerunning every computationally expensive stage.

## Environment

The project uses Python. Install the dependencies from the repository root:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements file includes packages for data processing, EDA, notebooks and the transformer-based model. The model notebook is intended to run in Google Colab; its runtime may need a compatible PyTorch/Transformers environment and access to the project's Google Drive files.

## Reproducibility notes

- The raw Reddit archives and the large processed dataset are distributed separately rather than committed to Git.
- The processed dataset is linked above and in the reports.
- The reaction-model workflow uses Google Colab and Google Drive paths configured inside the notebook.
- Some analysis and validation scripts rely on saved model predictions and intermediate CSV files in `data/reactions/` and `validation/results/`.
- The repository preserves earlier notebooks and superseded earlier checks in `archive/`; these are not part of the recommended main workflow.
- Paths and imports in the main parsing pipeline, EDA utilities, validation scripts and report-figure scripts have been updated to the new layout. The complete data pipeline still needs an end-to-end run with the externally stored raw archives and processed dataset.

## Notes on archived files

`archive/old_eda/eda.ipynb` is the earlier EDA notebook; `analysis/eda_final.ipynb` is the main notebook. `archive/early_homework4_checks/` contains three earlier checks (`Events_analyze.py`, `Event_tone_analyze.py`, and `Model_result.py`) that were superseded or overlap with the later validation workflow. They are retained for provenance, not deleted. `archive/old_utilities/` contains one-off utilities from earlier work.
