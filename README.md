# Multimodal Deep Learning for Solar Flare Forecasting

MSc research project, National College of Ireland. The task is to forecast whether an M or X class solar flare will occur in the next 24 hours, using SWAN-SF magnetic time series and SDOBenchmark images.

## Contents

- `notebook/Solar_Flare_Experiments_v2_more_models.ipynb`: the Google Colab notebook. It prepares the data, trains eight single-input models (XGBoost, Random Forest, LSTM, GRU, CNN, ResNet-18, small ResNet, XGBoost on image statistics), the CNN + LSTM fusion model and two averaging baselines, and writes the results.
- `outputs/`: result tables (`table_*.csv`, `summary.csv`, `msummary.csv`, `boot_table.csv`), figures (`fig_*.png`), trained weights (`*.pt`, `*.joblib`) and `results_for_thesis.txt`.
- `app/`: the Streamlit application (live forecast from JSOC data, stored test samples, result tables). See `app/README.md`.

## How to run

Open the notebook in Google Colab with a T4 GPU and run the cells from top to bottom. The raw data is not in this repository: SWAN-SF is on Harvard Dataverse (doi:10.7910/DVN/EBCFKM), SDOBenchmark is on Kaggle (fhnw-i4ds/sdobenchmark), and the HARP to NOAA list is from Stanford JSOC. Full steps are in the configuration manual.

To start the application:

    cd app
    pip install -r requirements.txt
    streamlit run app.py

## Protocol

Chronological split (train partitions 1 to 3, validation partition 4, test partition 5), three seeds (42, 7, 123), thresholds and the best model chosen on validation data, test set used once. The main score is the True Skill Statistic (TSS).
