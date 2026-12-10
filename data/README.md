# Data files

Large data files are intentionally not committed to this repository.

- **Raw Reddit archives:** download the monthly `.zst` files from Academic Torrents and place them in `data/raw/reddit/`.
- **Processed analysis dataset:** download `reddit_ukraine_support.csv` from [the Google Drive link referenced in the reports](https://drive.google.com/file/d/14pjAJBi9mvUPEnDtdSCYJPF38vRdKlmC/view?usp=sharing) and place it in `data/processed/`.
- **Reaction-model reference files:** the small hand-labelled samples, gold predictions and period/month summaries are kept in `data/reactions/`.

Generated intermediate files should go in `data/intermediate/`. Do not commit raw archives, large generated CSVs, model checkpoints or local caches.
