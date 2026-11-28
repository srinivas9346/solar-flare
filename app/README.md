# Solar flare forecast app

A Streamlit page that loads the trained models and forecasts whether an M or X flare will occur in the next 24 hours.

Tabs:

1. Live forecast: fetches the latest SHARP parameters of a current active region from Stanford JSOC and scores them with the saved LSTM and GRU. It needs an internet connection but no data files. Only 17 of the 24 parameters are available live, so the other seven are set to their training average.
2. Stored test samples: shows the CNN, LSTM, GRU and fusion models on 24 saved test samples. For this tab:
   - In Colab, run the cell in colab_make_demo_bundle.py at the end of the notebook. It downloads demo_bundle.npz and demo_meta.json.
   - Put both files in a folder called demo_data next to app.py.
3. Model results: the result tables of the thesis.
4. About.

Install and run:

    pip install -r requirements.txt
    streamlit run app.py
