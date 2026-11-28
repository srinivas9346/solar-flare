import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
import live
from models import SmallCNN, LSTMNet, GRUNet, FusionNet, load_weights

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "weights")
DATA = os.path.join(HERE, "demo_data")
CHANNELS = ["Magnetogram", "Continuum", "AIA 94", "AIA 131", "AIA 171"]
STEPS = ["12 h before", "5 h before", "1.5 h before", "10 min before"]
FUS = "Fusion (CNN + LSTM, frozen)"
THR = {FUS: 0.56, "CNN (images only)": 0.63, "LSTM (series only)": 0.88, "GRU (series only)": 0.42}

PARAMETER_INFO = [
    ('USFLUX', 'Total unsigned magnetic flux through the region: how much magnetic field it holds in total', 'Mx'),
    ('TOTPOT', 'Total photospheric free magnetic energy: the energy stored in the twisted part of the field that a flare can release', 'erg/cm'),
    ('R_VALUE', 'Magnetic flux next to the strong polarity inversion lines, where opposite polarities meet; a known flare precursor', 'Mx'),
    ('TOTUSJH', 'Total unsigned current helicity: how twisted the field and its electric currents are', 'G2/m'),
    ('TOTBSQ', 'Total magnitude of the Lorentz force', 'dyne'),
    ('TOTUSJZ', 'Total unsigned vertical electric current', 'A'),
    ('ABSNJZH', 'Absolute value of the net current helicity', 'G2/m'),
    ('SAVNCPP', 'Sum of the absolute net current of each polarity', 'A'),
    ('TOTFZ', 'Sum of the vertical (z) component of the Lorentz force', 'dyne'),
    ('MEANPOT', 'Mean free magnetic energy density', 'erg/cm3'),
    ('EPSZ', 'Vertical component of the Lorentz force, normalised', 'none'),
    ('MEANSHR', 'Mean shear angle: how far the field is from a plain potential field', 'degrees'),
    ('SHRGT45', 'Share of the area where the shear angle is above 45 degrees', 'percent'),
    ('MEANGAM', 'Mean angle of the field from the vertical', 'degrees'),
    ('MEANGBT', 'Mean gradient (steepness) of the total field', 'G/Mm'),
    ('MEANGBZ', 'Mean gradient of the vertical field', 'G/Mm'),
    ('MEANGBH', 'Mean gradient of the horizontal field', 'G/Mm'),
    ('MEANJZH', 'Mean current helicity', 'G2/m'),
    ('TOTFY', 'Sum of the y component of the Lorentz force', 'dyne'),
    ('MEANJZD', 'Mean vertical current density', 'mA/m2'),
    ('MEANALP', 'Mean twist parameter of the field', '1/Mm'),
    ('TOTFX', 'Sum of the x component of the Lorentz force', 'dyne'),
    ('EPSY', 'y component of the Lorentz force, normalised', 'none'),
    ('EPSX', 'x component of the Lorentz force, normalised', 'none'),
]

st.set_page_config(page_title="Solar flare forecast", layout="wide")


@st.cache_resource
def load_models():
    return {"fusion": load_weights(FusionNet(), f"{W}/fusion_cnn_lstm.pt"),
            "cnn": load_weights(SmallCNN(), f"{W}/a1_cnn.pt"),
            "lstm": load_weights(LSTMNet(), f"{W}/a2_lstm.pt"),
            "gru": load_weights(GRUNet(), f"{W}/a5_gru.pt")}


@st.cache_data
def load_demo():
    b = np.load(f"{DATA}/demo_bundle.npz")
    meta = json.load(open(f"{DATA}/demo_meta.json"))
    return {k: b[k] for k in b.files}, meta


def forecast(models, img_u8, seq, ch_mean, ch_std):
    x = img_u8.astype(np.float32) / 255.0
    x = (x - ch_mean[:, :, None, None]) / ch_std[:, :, None, None]
    img = torch.tensor(x.reshape(-1, 128, 128))[None]
    s = torch.tensor(seq)[None]
    with torch.no_grad():
        return {FUS: torch.sigmoid(models["fusion"](img, s)).item(),
                "CNN (images only)": torch.sigmoid(models["cnn"](img)).item(),
                "LSTM (series only)": torch.sigmoid(models["lstm"](s)).item(),
                "GRU (series only)": torch.sigmoid(models["gru"](s)).item()}


def show_parameter_help():
    with st.expander("What do these parameters mean?"):
        st.markdown("The 24 values are SHARP parameters computed from the HMI magnetic field images of one active region "
                    "(Bobra et al., 2014). Each is measured every 12 minutes. Strong, twisted and sheared fields that store a lot of "
                    "energy make a large flare more likely.")
        st.dataframe(pd.DataFrame(PARAMETER_INFO, columns=["Parameter", "Meaning", "Unit"]), hide_index=True, width="stretch")


def plot_series(values, names, chosen):
    fig, ax = plt.subplots(figsize=(9, 3))
    for f in chosen:
        ax.plot(values[:, names.index(f)], label=f)
    ax.set_xlabel("time step (12 min each, last 12 h)")
    ax.set_ylabel("scaled value")
    ax.legend(ncol=4, fontsize=8)
    st.pyplot(fig)


st.title("Solar flare forecast: will an M or X flare occur in the next 24 hours?")
st.caption("MSc thesis demo: multimodal deep learning (SDO images + SHARP magnetic time series). "
           "Research prototype, not an operational warning service.")

tab_live, tab_stored, tab_results, tab_about = st.tabs(
    ["Live forecast (experimental)", "Stored test samples", "Model results", "About"])

with tab_live:
    scaling = np.load(f"{W}/swan_scaling.npz")
    thr = json.load(open(f"{W}/swan_thresholds.json"))
    live_lstm = thr["lstm_live17"]
    st.markdown("Fetches the **latest SHARP magnetic parameters from Stanford JSOC** for a current active region, "
                "scales them like the training data, and scores them with the saved LSTM and GRU.")
    st.info(f"Live mode uses 17 of the 24 training parameters. Seven (TOTBSQ, TOTFZ, EPSZ, TOTFY, TOTFX, EPSY, EPSX) "
            f"are not available from the live JSOC feed and are set to their training average. On the held-out test period "
            f"({thr['n_test']:,} samples, {thr['test_flares']} flares) the LSTM in this reduced mode reached TSS "
            f"{live_lstm['test_tss']:.2f}, against {thr['lstm']['test_tss']:.2f} with all 24 parameters. "
            f"There is no ground truth for a live forecast.")

    if st.button("Load active regions now (press again to refresh)"):
        try:
            st.session_state["regions"] = live.active_regions()
        except Exception as e:
            st.error(f"Could not reach JSOC: {e}")

    regions = st.session_state.get("regions")
    if regions is not None and len(regions) > 0:
        labels = [f"HARP {r.HARPNUM}  |  NOAA {r.NOAA_ARS}  |  latest record {r.t:%Y-%m-%d %H:%M} UTC  |  USFLUX {r.USFLUX:.2e}"
                  for r in regions.itertuples()]
        i = st.selectbox("Active region (sorted by magnetic flux)", range(len(labels)), format_func=lambda k: labels[k])
        row = regions.iloc[i]
        try:
            X, n_real, t_end = live.region_series(row.HARPNUM, row.t)
        except Exception as e:
            st.error(f"Could not fetch the series: {e}")
            X = None

        if X is not None:
            if n_real < 45:
                st.warning(f"Only {n_real} of 60 time steps have data for this region, so treat the forecast with care.")
            Z = np.sign(X) * np.log1p(np.abs(X))
            Z = np.nan_to_num((Z - scaling["feat_mean"]) / scaling["feat_std"], nan=0.0).astype(np.float32)
            models = load_models()
            with torch.no_grad():
                z = torch.tensor(Z)[None]
                p_lstm = torch.sigmoid(models["lstm"](z)).item()
                p_gru = torch.sigmoid(models["gru"](z)).item()
            t_lstm = thr["lstm_live17"]["threshold"]
            t_gru = thr["gru_live17"]["threshold"]
            warn = p_lstm >= t_lstm
            message = (f"LSTM: {'WARNING, M/X flare expected within 24 h' if warn else 'no warning'} "
                       f"(probability {p_lstm:.2f}, threshold {t_lstm:.2f}) for the 24 h after {t_end:%Y-%m-%d %H:%M} UTC")
            if warn:
                st.error(message)
            else:
                st.success(message)
            rows = [{"Model": "LSTM (series only, live mode)", "Probability": round(p_lstm, 3), "Threshold": t_lstm,
                     "Says": "Flare" if p_lstm >= t_lstm else "No flare", "Test TSS in this mode": thr["lstm_live17"]["test_tss"]},
                    {"Model": "GRU (series only, live mode)", "Probability": round(p_gru, 3), "Threshold": t_gru,
                     "Says": "Flare" if p_gru >= t_gru else "No flare", "Test TSS in this mode": thr["gru_live17"]["test_tss"]}]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"Thresholds were chosen on the validation period for the 17-parameter input. "
                       f"{n_real} of 60 steps are real records.")
            available = [f for f in live.FEATURES if f not in live.MISSING7]
            chosen = st.multiselect("Parameters to plot", available, default=["USFLUX", "TOTPOT", "R_VALUE", "TOTUSJH"],
                                    key="live_plot")
            if chosen:
                plot_series(Z, live.FEATURES, chosen)
            show_parameter_help()

    with st.expander("Latest SDO images from NASA (full disk, for context only)"):
        if st.button("Load latest images"):
            try:
                images = live.latest_images()
                for col, (name, (im, stamp)) in zip(st.columns(5), images.items()):
                    col.image(im, caption=f"{name}\n{stamp}", width="stretch")
            except Exception as e:
                st.error(f"Could not load images: {e}")

with tab_stored:
    if not os.path.exists(f"{DATA}/demo_bundle.npz"):
        st.error("demo_data/demo_bundle.npz is missing. Run the cell in colab_make_demo_bundle.py at the end of the "
                 "notebook and put the two downloaded files into the demo_data folder.")
    else:
        models = load_models()
        d, meta = load_demo()
        samples = meta["samples"]
        names = [f"Sample {i + 1}: active region {s['ar']}, forecast from {s['forecast_start']}"
                 for i, s in enumerate(samples)]
        col1, col2 = st.columns([2, 1])
        with col1:
            pick = st.selectbox("Choose a test-period sample (taken from the held-out test years)",
                                range(len(names)), format_func=lambda i: names[i])
        with col2:
            st.write("")
            show_truth = st.checkbox("Reveal what actually happened", value=False)

        img = d["images"][pick]
        seq = d["seqs"][pick]
        probs = forecast(models, img, seq, d["ch_mean"], d["ch_std"])

        st.subheader("Forecast")
        warn = probs[FUS] >= THR[FUS]
        message = (f"Final model (fusion): {'WARNING, M/X flare expected within 24 h' if warn else 'no warning, M/X flare not expected'} "
                   f"(probability {probs[FUS]:.2f}, threshold {THR[FUS]:.2f})")
        if warn:
            st.error(message)
        else:
            st.success(message)
        rows = [{"Model": k, "Probability": round(v, 3), "Threshold": THR[k], "Says": "Flare" if v >= THR[k] else "No flare"}
                for k, v in probs.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Thresholds were chosen on the validation period (TSS-maximising), not on the test set. "
                   "Probabilities are not calibrated, so the threshold matters more than the raw value.")
        if show_truth:
            s = samples[pick]
            st.info(f"Actual outcome: peak flux {s['peak_flux']:.2e} W/m2 in the next 24 h, so the label is "
                    f"{'M/X flare (1)' if s['label'] == 1 else 'no M/X flare (0)'}.")

        st.subheader("Input 1: SDO images (4 time steps x 5 channels)")
        step = st.radio("Time step", range(4), format_func=lambda i: STEPS[i], horizontal=True, index=3)
        for j, col in enumerate(st.columns(5)):
            col.image(img[step, j], caption=CHANNELS[j], clamp=True, width="stretch")

        st.subheader("Input 2: SHARP magnetic parameters (60 steps, scaled)")
        chosen = st.multiselect("Parameters to plot", meta["features"], default=["USFLUX", "TOTPOT", "R_VALUE", "TOTUSJH"])
        if chosen:
            plot_series(seq, meta["features"], chosen)
        show_parameter_help()

with tab_results:
    st.subheader("Test results from the thesis (TSS is the main score)")
    st.markdown("**Own test sets (each dataset on its own test period)**")
    st.dataframe(pd.read_csv(f"{W}/summary.csv"), hide_index=True, width="stretch")
    st.markdown("**Matched test set (1,560 samples with 110 flares, fair comparison with the fusion model)**")
    st.dataframe(pd.read_csv(f"{W}/msummary.csv"), hide_index=True, width="stretch")
    st.caption("The fusion model with frozen branches is the final model chosen on validation data. "
               "A plain average of the CNN and LSTM probabilities ties it.")

with tab_about:
    st.markdown("""
**What the app does.** It loads four trained networks and forecasts, for a chosen active region, whether an
M-class or larger flare will occur in the next 24 hours.

**Models.** A CNN on 20 image channels, an LSTM and a GRU on 60 steps of 24 magnetic parameters, and the fusion model that
joins the CNN (128 numbers) and the LSTM (64 numbers) with a small head. In the final fusion model only the head is trained.

**Data.** SWAN-SF (time series) and SDOBenchmark (images), linked by nearest time within one hour.
The stored samples come from the held-out test period, so the models never saw them in training.

**Limits.** The matched test set has only 110 flares, probabilities are overconfident, and this is a research prototype.
""")
