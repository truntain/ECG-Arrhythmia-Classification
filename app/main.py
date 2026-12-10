"""MIT-BIH ECG viewer with reference annotations."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import wfdb

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from src.config import DATA_RAW_DIR, MIT_BIH_RECORDS
from src.preprocessing.segmentation import map_symbol_to_aami, select_mlii_channel

COLORS = {'N': '#2ca02c', 'S': '#ff7f0e', 'V': '#d62728',
          'F': '#9467bd', 'Q': '#7f7f7f'}


@st.cache_data(max_entries=4)
def load_header(record_id):
    return wfdb.rdheader(str(DATA_RAW_DIR / record_id))


@st.cache_data(max_entries=16)
def load_window(record_id, start_sample, end_sample):
    """Read [start, end); retain absolute annotation sample indices."""
    path = str(DATA_RAW_DIR / record_id)
    record = wfdb.rdrecord(path, sampfrom=start_sample, sampto=end_sample)
    signal, channel, index = select_mlii_channel(record)
    annotation = wfdb.rdann(path, 'atr', sampfrom=start_sample,
                           sampto=end_sample, shift_samps=False)
    rows = []
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        label = map_symbol_to_aami(symbol)
        if label is not None and start_sample <= sample < end_sample:
            rows.append((int(sample), sample / record.fs, symbol, label))
    beats = pd.DataFrame(rows, columns=['Mẫu', 'Thời gian (s)', 'Ký hiệu .atr', 'Lớp AAMI'])
    return signal, record.fs, channel, record.units[index], beats


def build_figure(signal, fs, start_sample, channel, unit, beats):
    fig = go.Figure(go.Scattergl(
        x=(np.arange(len(signal)) + start_sample) / fs, y=signal,
        mode='lines', name=f'ECG thô · {channel}',
        line=dict(color='#1f77b4', width=1),
        hovertemplate='%{x:.3f} s<br>%{y:.3f} ' + unit + '<extra>ECG</extra>'))
    for label, color in COLORS.items():
        selected = beats[beats['Lớp AAMI'] == label]
        if selected.empty:
            continue
        indices = selected['Mẫu'].to_numpy(dtype=int) - start_sample
        fig.add_trace(go.Scatter(
            x=selected['Thời gian (s)'], y=signal[indices], mode='markers',
            name=f'{label} · nhãn .atr ({len(selected)})',
            marker=dict(color=color, size=9, line=dict(color='white', width=1)),
            customdata=selected[['Ký hiệu .atr', 'Lớp AAMI', 'Mẫu']].to_numpy(),
            hovertemplate='%{x:.3f} s<br>.atr: %{customdata[0]}<br>AAMI: %{customdata[1]}'
                          '<br>Mẫu: %{customdata[2]}<extra>Nhãn tham chiếu</extra>'))
    fig.update_layout(height=500, xaxis_title='Thời gian từ đầu bản ghi (s)',
                      yaxis_title=f'Biên độ ({unit})', dragmode='zoom',
                      margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation='h'))
    return fig


def main():
    st.set_page_config(page_title='ECG Arrhythmia Classification - Group 27',
                       page_icon='❤️', layout='wide')
    st.title('Phân tích tín hiệu ECG · MIT-BIH')
    st.caption('Nhóm 27 · Sóng ECG thô và nhãn tham chiếu từ file .atr')
    st.info('Giai đoạn 1: nhãn lấy từ .atr, chưa có dự đoán AI hoặc độ tự tin.')
    available = [r for r in MIT_BIH_RECORDS
                 if all((DATA_RAW_DIR / f'{r}.{ext}').is_file() for ext in ('hea', 'dat', 'atr'))]
    if not available:
        st.warning('Chưa có bản ghi đầy đủ (.hea, .dat, .atr) trong data/raw/.')
        st.code(r'.\.venv\Scripts\python.exe -X utf8 data/download_mitbih.py --records 100 200', language='powershell')
        st.button('Kiểm tra lại dữ liệu')
        return
    record_id = st.sidebar.selectbox('Bản ghi MIT-BIH', available)
    try:
        header = load_header(record_id)
        duration = float(header.sig_len / header.fs)
        st.sidebar.caption(f'{header.fs:g} Hz · {duration:.2f} giây')
        start, end = st.sidebar.slider(
            'Khoảng thời gian (giây)', min_value=0.0, max_value=duration,
            value=(0.0, min(15.0, duration)), step=0.1, key=f'window_{record_id}')
        if start >= end:
            st.warning('Hãy chọn thời điểm kết thúc lớn hơn thời điểm bắt đầu.')
            return
        start_sample = int(np.ceil(start * header.fs))
        end_sample = min(header.sig_len, int(np.ceil(end * header.fs)))
        signal, fs, channel, unit, beats = load_window(record_id, start_sample, end_sample)
    except (OSError, ValueError, EOFError) as error:
        st.error(f'Không đọc được bản ghi {record_id}: {error}')
        return
    st.caption(f'Bản ghi {record_id} · Kênh {channel} · {fs:g} Hz · '
               f'Khoảng [{start:g}, {end:g}) giây · {len(beats)} nhịp có nhãn AAMI')
    st.plotly_chart(build_figure(signal, fs, start_sample, channel, unit, beats),
                    use_container_width=True, config={'scrollZoom': True, 'displaylogo': False})
    st.caption('N xanh lá · S cam · V đỏ · F tím · Q xám. Ưu tiên kênh MLII; '
               'dùng kênh đầu tiên nếu không có MLII. Bỏ ký hiệu phi nhịp theo ánh xạ AAMI của repo.')
    if beats.empty:
        st.info('Khoảng đang chọn không có nhịp thuộc 5 lớp AAMI trong .atr.')
    with st.expander('Đối chiếu nhãn .atr trong khoảng đang chọn'):
        st.dataframe(beats, use_container_width=True, hide_index=True)


if __name__ == '__main__':
    main()
