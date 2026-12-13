# Forest Fires Lab

Analyses what drives burned area in forest fires, with linear regression, Ridge, Lasso and logistic regression.

## Structure
- `data/forestfires.csv`: the dataset
- `src/data_prep.py`: loading, cleaning and features
- `src/evaluate.py`: cross-validation, diagnostics and classification metrics
- `notebooks/forest_fires_lab.ipynb`: the analysis and interpretation

## Setup 
Run these from the project folder.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install jupyterlab pandas numpy scipy matplotlib seaborn scikit-learn statsmodels

If creating the environment fails: `sudo apt update && sudo apt install python3-venv`

## Run
1. With `.venv` active, run `jupyter lab --no-browser` and leave it running.
2. Copy the URL containing `token=`.
3. In VS Code, open this folder, then open the notebook.
4. Select Kernel > Existing Jupyter Server > paste the URL > Python 3.
5. Click Restart, then Run All.

The first output should show `Shape: (517, 13)`.

## Main finding
The available variables carry very little information about burned area, so these models should not drive deployment decisions.
