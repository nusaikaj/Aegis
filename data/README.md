# Data

The full UNSW-NB15 dataset is **not** stored in this repository (large files are listed in `.gitignore`).

## Source and licence

- **Dataset:** UNSW-NB15, UNSW Canberra Cyber Range Lab
- **Link:** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Licence:** free for academic research; commercial use is not permitted; cite N. Moustafa and J. Slay (MilCIS 2015) and the related papers listed on the dataset page.

## How to download

1. Open the dataset page and click the **HERE** link (SharePoint folder).
2. Open **CSV Files → Training and Testing Sets** and download:
   - `UNSW_NB15_training-set.csv` (175,341 records)
   - `UNSW_NB15_testing-set.csv` (82,332 records)
3. From **CSV Files**, also download `NUSW-NB15_features.csv` (feature descriptions).
4. Put the three files in this `data/` folder (or in `Aegis/data/` in Google Drive when using Colab).

## Files committed here

| File | Rows | Purpose |
|---|---|---|
| `demo_traffic.csv` | 1,000 | Demo traffic for the Streamlit app: clean-test connections not used for training or threshold calibration, with true labels |

## Files created by the pipeline (not committed)

| File | Description |
|---|---|
| `train_clean.csv` | 101,040 training records after removing duplicates and resolving label conflicts |
| `test_clean.csv` | 82,332 test records with an `in_train` flag (8,541 rows also present in training) |
| `splits.pkl` | Train / validation / test splits used by every model notebook |
