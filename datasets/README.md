# Datasets

Raw competition CSV files are excluded from version control (`.gitignore`) in accordance with Kaggle competition rules and GitHub repository best practices.

## How to Obtain the Data

1. Visit the Kaggle competition page:
   [MLP Term 3 2025 Kaggle Assignment 1](https://www.kaggle.com/competitions/mlp-term-3-2025-kaggle-assignment-1)
2. Download the dataset archive and extract the following files into this `datasets/` folder:
   - `train.csv` (`10,000` rows × `9` columns)
   - `test.csv` (`3,320` rows × `8` columns)
   - `sample_submission.csv` (`3,320` rows × `2` columns)

Or via the Kaggle CLI (requires `~/.kaggle/kaggle.json`):
```bash
kaggle competitions download -c mlp-term-3-2025-kaggle-assignment-1 -p ./datasets
unzip ./datasets/mlp-term-3-2025-kaggle-assignment-1.zip -d ./datasets
```
