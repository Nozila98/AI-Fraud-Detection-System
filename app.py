import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import plotly.express as px
from fpdf import FPDF
import datetime

# 1. Page Configuration
st.set_page_config(page_title="AI Fraud Detection System", layout="wide", initial_sidebar_state="expanded")

# 2. Enhanced Styling
st.markdown("""
    <style>
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    [data-testid="stMetricValue"] { color: #000000 !important; }
    [data-testid="stMetricLabel"] { color: #333333 !important; }
    </style>
    """, unsafe_allow_html=True)

# 3. PDF Generation Function
def create_pdf(total, anomalies, pct, avg_amt):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Anomaly Detection Analysis Report", ln=True, align='C')
    
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Report Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(5)
    pdf.cell(200, 10, txt=f"Total Transactions Processed: {total:,}", ln=True)
    pdf.cell(200, 10, txt=f"Detected Anomalies: {anomalies} ({pct:.2f}%)", ln=True)
    pdf.cell(200, 10, txt=f"Average Anomaly Amount: ${avg_amt:.2f}", ln=True)
    
    pdf.ln(10)
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 10, txt="Disclaimer: This report was automatically generated using the Isolation Forest machine learning algorithm. Identified anomalies should be further investigated by security personnel.")
    
    return pdf.output(dest='S').encode('latin-1')

# 4. Data Loading with Caching
@st.cache_data
def load_data(file):
    return pd.read_csv(file)

# 5. User Instructions
with st.expander("📖 User Guide: How to use this system"):
    st.write("""
    1. **Data Upload:** Use the sidebar to upload your transaction history in CSV format.
    2. **Model Sensitivity:** Adjust the 'Contamination' slider. A higher value will flag more transactions as suspicious.
    3. **Analysis:** The AI will automatically process the data. Red points on the chart represent detected anomalies.
    4. **Reporting:** Click 'Download PDF Report' to save a summary of the findings.
    """)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2092/2092663.png", width=100)
    st.header("Control Panel")
    uploaded_file = st.file_uploader("Upload Transaction CSV", type="csv")
    st.divider()
    st.header("Algorithm Settings")
    contam = st.slider("Contamination (Sensitivity)", 0.001, 0.05, 0.017, 0.001)
    st.caption("This parameter defines the proportion of outliers expected in the data.")

# --- MAIN DASHBOARD ---
st.title("🛡️ AI-Powered Business Transaction Monitoring")

if uploaded_file is not None:
    df = load_data(uploaded_file)
    
    # Model Execution
    X = df.drop(['Class'], axis=1, errors='ignore')
    model = IsolationForest(contamination=contam, random_state=42, n_jobs=-1)
    
    with st.spinner('AI is analyzing transactions...'):
        df['is_anomaly'] = model.fit_predict(X)
        df['is_anomaly'] = df['is_anomaly'].map({1: 'Normal', -1: 'Anomaly'})

    # --- METRICS ---
    total_tx = len(df)
    anoms_df = df[df['is_anomaly'] == 'Anomaly']
    total_anomalies = len(anoms_df)
    anomaly_pct = (total_anomalies / total_tx) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Transactions", f"{total_tx:,}")
    m2.metric("Detected Anomalies", total_anomalies, delta=f"{anomaly_pct:.2f}%", delta_color="inverse")
    
    avg_fraud = anoms_df['Amount'].mean() if total_anomalies > 0 else 0
    m3.metric("Avg. Anomaly Value", f"${avg_fraud:.2f}")

    st.divider()

    # --- REPORTING & VISUALIZATION ---
    col1, col2 = st.columns([6, 4])

    with col1:
        st.subheader("📊 Interactive Anomaly Map")
        fig = px.scatter(df.head(5000), x='Time', y='Amount', color='is_anomaly',
                         color_discrete_map={'Normal': '#3498db', 'Anomaly': '#e74c3c'},
                         template='plotly_white', height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🔍 Suspicious Activity Log")
        st.dataframe(anoms_df[['Time', 'Amount']].head(100), use_container_width=True, height=350)
        
        # PDF Report Button
        pdf_report = create_pdf(total_tx, total_anomalies, anomaly_pct, avg_fraud)
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_report,
            file_name="AI_Fraud_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    # --- SCIENTIFIC ANALYSIS ---
    with st.expander("📈 Scientific Feature Analysis (For Thesis)"):
        st.write("Comparison of mean values between Normal and Anomaly classes:")
        stats = df.groupby('is_anomaly').mean(numeric_only=True).T
        st.table(stats.head(10))

else:
    st.info("👋 Welcome! Please upload a transaction file in the sidebar to start the AI analysis.")