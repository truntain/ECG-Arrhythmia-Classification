"""MIT-BIH ECG Viewer & Real-time Arrhythmia Classification (XGBoost Tuned)."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import wfdb

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CLASS_NAMES,
    DATA_RAW_DIR,
    ID_TO_LABEL,
    MIT_BIH_RECORDS,
    SAVED_MODELS_DIR,
    WINDOW_AFTER_R,
    WINDOW_BEFORE_R,
)
from src.features.extraction import extract_all_features
from src.preprocessing.denoising import bandpass_filter
from src.preprocessing.segmentation import map_symbol_to_aami, select_mlii_channel

COLORS = {
    'N': '#16a34a',
    'S': '#ea580c',
    'V': '#dc2626',
    'F': '#7c3aed',
    'Q': '#4b5563',
}

SHORT_LABELS = {
    'N': 'N · Bình thường',
    'S': 'S · Ngoại tâm thu trên thất',
    'V': 'V · Ngoại tâm thu thất (Nguy hiểm)',
    'F': 'F · Nhịp hỗn hợp',
    'Q': 'Q · Không xác định',
}

CUSTOM_CSS = """
<style>
    html, body, [class*="css"] {
        font-size: 18px !important;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 1.3rem;
    }
    h1 {
        font-size: 2.4rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
        margin-bottom: 0.6rem !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 310px !important;
    }
    section[data-testid="stSidebar"] h3 {
        font-size: 22px !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] label p,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"],
    section[data-testid="stSidebar"] .stSlider div {
        font-size: 18px !important;
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] code {
        font-size: 17px !important;
        font-weight: 700 !important;
        color: #0f172a !important;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] div {
        font-size: 18px !important;
        font-weight: 700 !important;
        color: #334155 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        font-size: 34px !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }
    .status-card {
        display: flex;
        align-items: center;
        gap: 18px;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 22px;
        margin: 14px 0 18px 0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .status-card-danger {
        border-color: #fca5a5;
        background: linear-gradient(90deg, #fff5f5 0%, #ffffff 45%);
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 16px;
        border-radius: 999px;
        font-size: 16px;
        font-weight: 800;
        letter-spacing: 0.3px;
        white-space: nowrap;
    }
    .badge-safe { background-color: #dcfce7; color: #15803d; }
    .badge-warn { background-color: #ffedd5; color: #c2410c; }
    .badge-danger { background-color: #fee2e2; color: #b91c1c; }
    .status-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-safe { background-color: #16a34a; }
    .dot-warn { background-color: #ea580c; }
    .dot-danger { background-color: #dc2626; }
    .status-body {
        font-size: 19px;
        color: #0f172a;
        line-height: 1.45;
    }
    .status-sub {
        font-size: 16px;
        color: #334155;
        margin-top: 3px;
    }
    .legend-note {
        font-size: 17px;
        color: #1e293b;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 8px;
    }
</style>
"""


@st.cache_resource
def load_ai_artifacts():
    """Load saved StandardScaler+PCA pipeline and tuned XGBoost model."""
    pipe_path = SAVED_MODELS_DIR / 'feature_pipeline.joblib'
    model_path = SAVED_MODELS_DIR / 'best_model.joblib'
    if not (pipe_path.is_file() and model_path.is_file()):
        return None, None
    pipeline = joblib.load(pipe_path)
    model_bundle = joblib.load(model_path)
    return pipeline, model_bundle


@st.cache_data(max_entries=4)
def load_header(record_id):
    return wfdb.rdheader(str(DATA_RAW_DIR / record_id))


@st.cache_data(max_entries=16)
def analyze_window(record_id, start_sample, end_sample, apply_filter=True):
    """Read padded window, denoise, extract features, and run XGBoost inference."""
    path = str(DATA_RAW_DIR / record_id)
    header = wfdb.rdheader(path)
    pad = 720  # 2 seconds padding for zero-phase filter & R-R context
    read_from = max(0, start_sample - pad)
    read_to = min(header.sig_len, end_sample + pad)

    record = wfdb.rdrecord(path, sampfrom=read_from, sampto=read_to)
    raw_signal, channel, index = select_mlii_channel(record)
    fs = float(record.fs)
    clean_signal = bandpass_filter(raw_signal, fs=fs) if apply_filter else raw_signal.astype(np.float32)

    annotation = wfdb.rdann(path, 'atr', sampfrom=read_from, sampto=read_to, shift_samps=False)

    valid_samples = []
    valid_symbols = []
    valid_aami = []
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        label = map_symbol_to_aami(symbol)
        if label is not None:
            valid_samples.append(int(sample))
            valid_symbols.append(symbol)
            valid_aami.append(label)

    # Filter beats inside [start_sample, end_sample) that have full [-90, +160] window
    beat_windows = []
    pre_rrs = []
    post_rrs = []
    rows = []

    n_valid = len(valid_samples)
    for i, (sample, sym, true_lbl) in enumerate(zip(valid_samples, valid_symbols, valid_aami)):
        if not (start_sample <= sample < end_sample):
            continue
        rel = sample - read_from
        if rel - WINDOW_BEFORE_R < 0 or rel + WINDOW_AFTER_R > len(clean_signal):
            continue
        beat = clean_signal[rel - WINDOW_BEFORE_R: rel + WINDOW_AFTER_R]
        pre_rr = (sample - valid_samples[i - 1]) if i > 0 else int(0.8 * fs)
        post_rr = (valid_samples[i + 1] - sample) if i + 1 < n_valid else pre_rr
        beat_windows.append(beat)
        pre_rrs.append(pre_rr)
        post_rrs.append(post_rr)
        rows.append({
            'Mẫu': sample,
            'Thời gian (s)': round(sample / fs, 3),
            'Ký hiệu .atr': sym,
            'Nhãn gốc (.atr)': true_lbl,
        })

    beats_df = pd.DataFrame(rows)
    pipeline, model_bundle = load_ai_artifacts()
    ai_enabled = False
    model_name = 'Chưa nạp mô hình'

    if not beats_df.empty and pipeline is not None and model_bundle is not None:
        X_beats = np.asarray(beat_windows, dtype=np.float32)
        pre_arr = np.asarray(pre_rrs, dtype=np.int32)
        post_arr = np.asarray(post_rrs, dtype=np.int32)
        rec_arr = np.full(len(beats_df), record_id)

        X_feat, _ = extract_all_features(
            X_beats,
            pre_arr,
            post_arr,
            rec_arr,
            wavelet=pipeline.get('wavelet', 'db4'),
            level=pipeline.get('wavelet_level', 4),
        )
        X_scaled = pipeline['scaler'].transform(X_feat)
        X_pca = pipeline['pca'].transform(X_scaled)

        clf = model_bundle['model']
        probs = clf.predict_proba(X_pca)
        pred_ids = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1) * 100.0

        beats_df['Dự đoán AI'] = [ID_TO_LABEL[int(pid)] for pid in pred_ids]
        beats_df['Độ tin cậy (%)'] = np.round(confidences, 1)
        beats_df['Khớp .atr'] = np.where(beats_df['Dự đoán AI'] == beats_df['Nhãn gốc (.atr)'], 'Đúng', 'Sai')
        ai_enabled = True
        model_name = model_bundle.get('model_name', 'XGBoost (Tuned)')
    elif not beats_df.empty:
        beats_df['Dự đoán AI'] = beats_df['Nhãn gốc (.atr)']
        beats_df['Độ tin cậy (%)'] = np.nan
        beats_df['Khớp .atr'] = '—'

    # Slice display signal strictly to [start_sample, end_sample)
    disp_start = start_sample - read_from
    disp_end = end_sample - read_from
    disp_signal = clean_signal[disp_start:disp_end]

    # Average BPM in this window
    bpm = 0.0
    if len(pre_rrs) > 0:
        mean_rr_sec = float(np.mean(pre_rrs)) / fs
        if mean_rr_sec > 0:
            bpm = 60.0 / mean_rr_sec

    return disp_signal, fs, channel, record.units[index], beats_df, bpm, ai_enabled, model_name


def build_figure(signal, fs, start_sample, channel, unit, beats_df, ai_enabled, apply_filter):
    sig_label = f'ECG đã lọc Bandpass 0.5–45 Hz · {channel}' if apply_filter else f'ECG thô · {channel}'
    fig = go.Figure(go.Scattergl(
        x=(np.arange(len(signal)) + start_sample) / fs,
        y=signal,
        mode='lines',
        name=sig_label,
        line=dict(color='#1d4ed8', width=1.6),
        hovertemplate='Thời gian: %{x:.3f} s<br>Biên độ: %{y:.3f} ' + unit + '<extra>Tín hiệu ECG</extra>',
    ))

    if not beats_df.empty:
        col_label = 'Dự đoán AI'
        for label, color in COLORS.items():
            selected = beats_df[beats_df[col_label] == label]
            if selected.empty:
                continue
            indices = selected['Mẫu'].to_numpy(dtype=int) - start_sample
            valid_mask = (indices >= 0) & (indices < len(signal))
            selected = selected[valid_mask]
            indices = indices[valid_mask]
            if selected.empty:
                continue

            if ai_enabled:
                custom = selected[['Dự đoán AI', 'Độ tin cậy (%)', 'Nhãn gốc (.atr)', 'Mẫu']].to_numpy()
                hover = (
                    'Thời gian: %{x:.3f} s<br>'
                    '<b>Dự đoán AI: %{customdata[0]} (%{customdata[1]:.1f}%)</b><br>'
                    'Nhãn gốc .atr: %{customdata[2]}<br>'
                    'Chỉ số mẫu: %{customdata[3]}<extra></extra>'
                )
            else:
                custom = selected[['Ký hiệu .atr', 'Nhãn gốc (.atr)', 'Mẫu']].to_numpy()
                hover = (
                    'Thời gian: %{x:.3f} s<br>'
                    'Ký hiệu .atr: %{customdata[0]}<br>'
                    'Lớp AAMI: %{customdata[1]}<extra></extra>'
                )

            marker_size = 13 if label == 'V' else 11
            marker_symbol = 'diamond' if label == 'V' else 'circle'
            fig.add_trace(go.Scatter(
                x=selected['Thời gian (s)'],
                y=signal[indices],
                mode='markers',
                name=f'{SHORT_LABELS[label]} ({len(selected)})',
                marker=dict(
                    color=color,
                    size=marker_size,
                    symbol=marker_symbol,
                    line=dict(color='white', width=1.5),
                ),
                customdata=custom,
                hovertemplate=hover,
            ))

    fig.update_layout(
        height=520,
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(size=17, color='#0f172a'),
        xaxis=dict(
            title=dict(text='<b>Thời gian từ đầu bản ghi (giây)</b>', font=dict(size=20, color='#0f172a')),
            tickfont=dict(size=17, color='#0f172a'),
            gridcolor='#e2e8f0',
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=f'<b>Biên độ ({unit})</b>', font=dict(size=20, color='#0f172a')),
            tickfont=dict(size=17, color='#0f172a'),
            gridcolor='#e2e8f0',
            zerolinecolor='#94a3b8',
            zerolinewidth=1,
        ),
        dragmode='zoom',
        margin=dict(l=75, r=25, t=65, b=65),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.03,
            xanchor='left',
            x=0,
            font=dict(size=18, color='#0f172a'),
            bgcolor='rgba(248, 250, 252, 0.95)',
            bordercolor='#cbd5e1',
            borderwidth=1,
        ),
    )
    return fig


def main():
    st.set_page_config(
        page_title='Phân loại Rối loạn Nhịp tim ECG - Nhóm 27',
        page_icon='❤️',
        layout='wide',
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title('Hệ thống Phân tích ECG & Cảnh báo Rối loạn Nhịp tim')

    available = [
        r for r in MIT_BIH_RECORDS
        if all((DATA_RAW_DIR / f'{r}.{ext}').is_file() for ext in ('hea', 'dat', 'atr'))
    ]
    if not available:
        st.warning('Chưa có bản ghi đầy đủ (.hea, .dat, .atr) trong data/raw/.')
        st.code(r'python data/download_mitbih.py --records 100 200', language='powershell')
        return

    st.sidebar.markdown('### Cấu hình theo dõi ECG')
    default_idx = available.index('100') if '100' in available else 0
    record_id = st.sidebar.selectbox('Chọn bản ghi MIT-BIH', available, index=default_idx)
    apply_filter = st.sidebar.checkbox('Lọc nhiễu Bandpass (0.5–45 Hz)', value=True)

    try:
        header = load_header(record_id)
        duration = float(header.sig_len / header.fs)
        st.sidebar.markdown(f'**Tần số lấy mẫu:** `{header.fs:g} Hz`  \n**Thời lượng:** `{duration:.0f} giây`')
        start, end = st.sidebar.slider(
            'Khoảng thời gian hiển thị (giây)',
            min_value=0.0,
            max_value=duration,
            value=(0.0, min(12.0, duration)),
            step=0.5,
            key=f'window_{record_id}',
        )
        if start >= end:
            st.warning('Hãy chọn thời điểm kết thúc lớn hơn thời điểm bắt đầu.')
            return

        start_sample = int(np.ceil(start * header.fs))
        end_sample = min(header.sig_len, int(np.ceil(end * header.fs)))
        signal, fs, channel, unit, beats_df, bpm, ai_enabled, model_name = analyze_window(
            record_id, start_sample, end_sample, apply_filter=apply_filter
        )
    except (OSError, ValueError, EOFError) as error:
        st.error(f'Không đọc được bản ghi {record_id}: {error}')
        return

    # KPI Summary Cards
    total_beats = len(beats_df)
    v_beats = beats_df[beats_df['Dự đoán AI'] == 'V'] if total_beats else pd.DataFrame()
    s_beats = beats_df[beats_df['Dự đoán AI'] == 'S'] if total_beats else pd.DataFrame()
    n_v = len(v_beats)
    n_s = len(s_beats)
    acc_str = (
        f"{(beats_df['Khớp .atr'] == 'Đúng').mean() * 100:.1f}%"
        if (total_beats and ai_enabled) else '—'
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Nhịp tim trung bình', f'{bpm:.1f} BPM')
    c2.metric('Tổng nhịp phân tích', f'{total_beats} nhịp')
    c3.metric('Ngoại tâm thu thất (V)', f'{n_v} nhịp')
    c4.metric('Độ khớp nhãn bác sĩ (.atr)', acc_str)

    # Medical Status Card
    if n_v > 0:
        v_times = ', '.join(f'{t:.2f}s' for t in v_beats['Thời gian (s)'].head(8))
        st.markdown(
            f'<div class="status-card status-card-danger">'
            f'<span class="status-badge badge-danger"><span class="status-dot dot-danger"></span>CẢNH BÁO NGUY HIỂM</span>'
            f'<div class="status-body">Phát hiện <b>{n_v} nhịp ngoại tâm thu thất (Lớp V)</b> trong khoảng [{start:g}s, {end:g}s].'
            f'<div class="status-sub">Thời điểm xuất hiện: <b>{v_times}</b> · Khuyến nghị bác sĩ kiểm tra khẩn cấp.</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif n_s >= 2 or (total_beats > 0 and (n_s / total_beats) > 0.15):
        s_times = ', '.join(f'{t:.2f}s' for t in s_beats['Thời gian (s)'].head(8))
        st.markdown(
            f'<div class="status-card">'
            f'<span class="status-badge badge-warn"><span class="status-dot dot-warn"></span>CẦN THEO DÕI</span>'
            f'<div class="status-body">Phát hiện <b>{n_s} nhịp ngoại tâm thu trên thất (Lớp S)</b> trong khoảng [{start:g}s, {end:g}s].'
            f'<div class="status-sub">Thời điểm xuất hiện: <b>{s_times}</b></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-card">'
            f'<span class="status-badge badge-safe"><span class="status-dot dot-safe"></span>NHỊP BÌNH THƯỜNG</span>'
            f'<div class="status-body">Không phát hiện nhịp ngoại tâm thu thất nguy hiểm (Lớp V).'
            f'<div class="status-sub">Bản ghi <b>{record_id}</b> · Kênh <b>{channel}</b> · Khoảng [{start:g}s, {end:g}s] · Mô hình <b>{model_name}</b></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Interactive ECG Waveform Chart
    fig = build_figure(signal, fs, start_sample, channel, unit, beats_df, ai_enabled, apply_filter)
    st.plotly_chart(fig, use_container_width=True, config={'scrollZoom': True, 'displaylogo': False})

    st.markdown(
        '<div class="legend-note"><b>Chú giải 5 lớp chuẩn AAMI EC57:</b> &nbsp;'
        '<span style="color:#16a34a;font-weight:700;">● N: Bình thường</span> &nbsp;|&nbsp; '
        '<span style="color:#ea580c;font-weight:700;">● S: Ngoại tâm thu trên thất</span> &nbsp;|&nbsp; '
        '<span style="color:#dc2626;font-weight:700;">◆ V: Ngoại tâm thu thất (Nguy hiểm)</span> &nbsp;|&nbsp; '
        '<span style="color:#7c3aed;font-weight:700;">● F: Nhịp hỗn hợp</span> &nbsp;|&nbsp; '
        '<span style="color:#4b5563;font-weight:700;">● Q: Không xác định</span></div>',
        unsafe_allow_html=True,
    )

    with st.expander('Bảng chi tiết từng nhịp tim (Dự đoán AI đối chiếu nhãn bác sĩ .atr)', expanded=False):
        if beats_df.empty:
            st.info('Khoảng đang chọn không có nhịp thuộc 5 lớp AAMI.')
        else:
            st.dataframe(beats_df, use_container_width=True, hide_index=True)


if __name__ == '__main__':
    main()
