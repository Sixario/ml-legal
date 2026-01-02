"""
Legal AI Prediction System - Main Analysis Page
Page 1: Analyze documents and get predictions
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
import time
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from config import SYSTEM_CONFIG
from inference_engine import LegalAIPredictionEngine

# Page configuration
st.set_page_config(
    page_title="Legal AI Prediction System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .quality-pass {
    color:black;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .quality-caution {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .quality-warning {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .quality-text-pass {
        color: #155724;
        font-weight: 600;
    }
    .quality-text-caution {
        color: #856404;
        font-weight: 600;
    }
    .quality-text-warning {
        color: #721c24;
        font-weight: 600;
    }
    .metric-box {
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    .error-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 12px;
        margin: 8px 0;
        border-radius: 4px;
    }
    .citation-box {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 10px;
        margin: 5px 0;
        border-radius: 4px;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# History file path
HISTORY_FILE = "prediction_history.json"


def load_history():
    """Load prediction history from file"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
        except:
            return []
    return []


def save_history(history):
    """Save prediction history to file"""
    try:
        with open(HISTORY_FILE, 'w') as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        st.error(f"Error saving history: {str(e)}")


def add_to_history(result: Dict[str, Any]):
    """Add prediction to history and save"""
    history = load_history()
    result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history.append(result)
    save_history(history)
    return history


@st.cache_resource(show_spinner=True)
def load_engine():
    """Load the prediction engine (cached for performance)"""
    with st.spinner("Loading AI models... This may take a minute."):
        return LegalAIPredictionEngine(artifacts_dir=SYSTEM_CONFIG.data.artifacts_dir)


def safe_read_json(path: str) -> Dict[str, Any]:
    """Safely read JSON file"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"error": str(e)}


def display_metrics_sidebar():
    """Display training metrics in sidebar"""
    st.sidebar.header("📊 System Status")
    metrics_path = os.path.join(SYSTEM_CONFIG.data.artifacts_dir, "metrics.json")
    metrics = safe_read_json(metrics_path)
    
    if metrics and "error" not in metrics:
        st.sidebar.subheader("Training Metrics")
        col1, col2 = st.sidebar.columns(2)
        with col1:
            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
            st.metric("F1 (Weighted)", f"{metrics.get('f1_weighted', 0):.3f}")
        with col2:
            st.metric("Precision", f"{metrics.get('precision_weighted', 0):.3f}")
            st.metric("Recall", f"{metrics.get('recall_weighted', 0):.3f}")
        st.sidebar.metric("Training Time", f"{metrics.get('total_runtime_min', 0):.1f} min")
        
        st.sidebar.subheader("Dataset Info")
        st.sidebar.write(f"Train: {metrics.get('n_train', 0)} cases")
        st.sidebar.write(f"Validation: {metrics.get('n_val', 0)} cases")
        st.sidebar.write(f"Test: {metrics.get('n_test', 0)} cases")
    else:
        st.sidebar.warning("⚠️ Training metrics not available")
    
    cm_path = os.path.join(SYSTEM_CONFIG.data.reports_dir, "confusion_matrix.png")
    if os.path.exists(cm_path):
        st.sidebar.subheader("Confusion Matrix")
        st.sidebar.image(cm_path, width=300)


def get_quality_assessment(result: Dict[str, Any]) -> tuple:
    """Determine quality assessment with multiple error checks"""
    error_risk = result.get("risk", {}).get("error_risk_0_100", 50)
    stats = result.get("document_stats", {})
    citations = stats.get("total_citations", 0)
    n_words = stats.get("n_words", 0)
    
    # Collect ALL errors, not just first one
    errors = []
    
    if n_words < 50:
        errors.append(f"Document too short ({n_words} words). Minimum 50 words required.")
    
    if citations == 0:
        errors.append("No legal citations found. This is unusual for a judgment.")
    
    # If multiple CRITICAL errors, show them all
    if len(errors) > 0:
        error_message = " | ".join(errors)
        return (
            "❌ CRITICAL ERROR",
            "quality-warning",
            "quality-text-warning",
            error_message,
            "🔴 REVIEW MANUALLY - Prediction unreliable"
        )
    
    # Check for moderate issues
    if error_risk >= 45:
        return (
            "🟡 CAUTION",
            "quality-caution",
            "quality-text-caution",
            f"Moderate risk detected ({error_risk}/100). Document quality is acceptable but verify.",
            "✓ USE BUT VERIFY - Prediction is reasonable, manual verification recommended"
        )
    
    # All good
    return (
        "✅ PASS",
        "quality-pass",
        "quality-text-pass",
        f"Document quality is good ({error_risk}/100 risk). Prediction is reliable.",
        "✅ CONFIDENT - High quality prediction"
    )



def display_quality_assessment(result: Dict[str, Any]):
    """Display quality assessment box"""
    status, box_class, text_class, message, action = get_quality_assessment(result)
    
    html = f"""
    <div class="{box_class}">
        <div class="{text_class}">{status}</div>
        <div>{message}</div>
        <div style="margin-top: 8px; font-size: 14px;"><strong>Action:</strong> {action}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def display_error_check_results(error_results: Dict[str, Any]):
    """Display error checking results"""
    st.markdown("### ⚠️ Error Check Results")
    
    if error_results['has_errors']:
        st.error("🔴 Critical Errors Found")
        for error in error_results['errors']:
            st.markdown(f'<div class="error-box">❌ {error}</div>', unsafe_allow_html=True)
    else:
        st.success("✅ No Critical Errors Found")
    
    if error_results['warnings']:
        st.warning("⚠️ Warnings")
        for warning in error_results['warnings']:
            st.markdown(f'<div class="error-box">⚠️ {warning}</div>', unsafe_allow_html=True)
    
    st.markdown("### 🔍 Document Analysis")
    stats = error_results['statistics']
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Words", stats['n_words'])
    with col2:
        st.metric("Sentences", stats['n_sentences'])
    with col3:
        st.metric("Citations", stats['total_citations'])
    with col4:
        st.metric("Avg Words/Sent", f"{stats['avg_words_per_sentence']:.1f}")
    
    st.markdown("### ⚠️ Quality Flags")
    flags = error_results['structural_flags']
    flag_messages = []
    
    if flags.get('too_short_document'):
        flag_messages.append("🔴 Document is too short")
    if flags.get('too_long_document'):
        flag_messages.append("🟡 Document is unusually long")
    if flags.get('no_citations'):
        flag_messages.append("🔴 No legal citations found")
    if flags.get('low_citation_density'):
        flag_messages.append("🟡 Citation density is low")
    if flags.get('high_citation_density'):
        flag_messages.append("🟡 Citation density is unusually high")
    if flags.get('too_simple_sentences'):
        flag_messages.append("🟡 Sentences are too simple")
    if flags.get('overly_complex_sentences'):
        flag_messages.append("🟡 Sentences are overly complex")
    
    if flag_messages:
        for msg in flag_messages:
            st.markdown(f'<div class="error-box">{msg}</div>', unsafe_allow_html=True)
    else:
        st.success("✅ All quality checks passed")


def display_citations(citations: List[str]):
    """Display citations"""
    st.markdown("### 📚 Citations")
    if citations:
        st.write(f"Found **{len(citations)}** legal citations:")
        for idx, citation in enumerate(citations, 1):
            st.markdown(f'<div class="citation-box">{idx}. {citation}</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ No citations found in document")


def display_ai_explanation(explanation: str):
    """Display AI explanation"""
    st.markdown("### 🧠 AI Explanation")
    st.info(explanation)

def display_prediction_results(result: Dict[str, Any], runtime: float):
    """Display prediction results with critical error override"""
    st.markdown("---")
    st.markdown("### 🎯 Prediction Results")
    
    # CHECK FOR CRITICAL ERRORS FIRST
    stats = result.get('document_stats', {})
    n_words = stats.get('n_words', 0)
    citations = stats.get('total_citations', 0)
    
    # If critical errors, OVERRIDE the confidence and risk
    has_critical_errors = (n_words < 50 or citations == 0)
    
    if has_critical_errors:
        # Force confidence to be LOW
        display_confidence = 0.15  # 15% instead of what the model said
        display_risk = 95  # Force error risk to 95/100
        result['confidence']['value'] = display_confidence  # Override
        result['risk']['error_risk_0_100'] = display_risk  # Override
    else:
        display_confidence = result['confidence']['value']
        display_risk = result['risk']['error_risk_0_100']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown("**Predicted Outcome**")
        
        # Show with warning icon if critical error
        outcome_text = result['predicted_outcome']
        if has_critical_errors:
            outcome_text = f"⚠️ {outcome_text} (UNRELIABLE)"
        
        st.markdown(f"<h2 style='color: #2c3e50; margin: 10px 0;'>{outcome_text}</h2>", 
                   unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown("**Confidence**")
        
        # Show FORCED low confidence with red color if critical
        conf_color = "#dc3545" if has_critical_errors else "#2c3e50"
        st.markdown(f"<h2 style='color: {conf_color}; margin: 10px 0;'>{display_confidence:.2%}</h2>", 
                   unsafe_allow_html=True)
        if has_critical_errors:
            st.markdown("<small style='color: #dc3545;'>⚠️ Forced Low</small>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown("**Error Risk**")
        
        # Show FORCED high risk with red color if critical
        risk_color = "#dc3545" if has_critical_errors else "#2c3e50"
        st.markdown(f"<h2 style='color: {risk_color}; margin: 10px 0;'>{display_risk}/100</h2>", 
                   unsafe_allow_html=True)
        if has_critical_errors:
            st.markdown("<small style='color: #dc3545;'>⚠️ Forced High</small>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        agreement = result['confidence']['ensemble_agreement']
        st.markdown("**Model Agreement**")
        st.markdown(f"<h2 style='color: #2c3e50; margin: 10px 0;'>{agreement:.1%}</h2>", 
                   unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Show BIG WARNING if critical errors
    if has_critical_errors:
        st.error("🚨 **CRITICAL ERROR DETECTED** - Confidence and Risk have been automatically adjusted. Do not trust this prediction!")
    
    st.markdown("### 🔍 Quality Assessment")
    display_quality_assessment(result)
    
    # Rest of the function continues as before...
    st.markdown("### 📊 Outcome Probabilities")
    probs = result.get('outcome_probabilities', {})
    
    if probs:
        col1, col2, col3 = st.columns(3)
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        for idx, (outcome, prob) in enumerate(sorted_probs[:3]):
            with (col1 if idx == 0 else col2 if idx == 1 else col3):
                st.metric(outcome.capitalize(), f"{prob:.2%}")
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(probs.keys()),
                y=list(probs.values()),
                marker_color=['#28a745', '#6c757d', '#dc3545']
            )
        ])
        fig.update_layout(
            title="Prediction Confidence Across Classes",
            xaxis_title="Outcome Category",
            yaxis_title="Probability",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📄 Document Analysis")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Words", int(stats['n_words']))
    with col2:
        st.metric("Sentences", int(stats['n_sentences']))
    with col3:
        st.metric("Citations", int(stats['total_citations']))
    with col4:
        st.metric("Citation Density", f"{stats['citation_density']:.3f}")
    with col5:
        st.metric("Avg Words/Sent", f"{stats['avg_words_per_sentence']:.1f}")
    
    display_citations(result.get('citations', []))
    
    st.markdown("### ⚠️ Risk Component Breakdown")
    risk = result['risk']
    
    risk_df = pd.DataFrame({
        'Component': ['Embedding Anomaly', 'Feature Anomaly', 'Structural Score'],
        'Score': [
            risk['embedding_anomaly'],
            risk['feature_anomaly'],
            risk['structural_score']
        ]
    })
    
    fig = go.Figure(data=[
        go.Bar(
            x=risk_df['Component'],
            y=risk_df['Score'],
            marker_color=['#ff6b6b', '#ffa500', '#ffd700']
        )
    ])
    fig.update_layout(
        title="Anomaly Scores by Component (Lower is Better)",
        yaxis_title="Anomaly Score",
        height=350,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)
    
    if result.get('explanation'):
        display_ai_explanation(result['explanation'])
    
    st.caption(f"⏱️ Prediction computed in {runtime:.2f} seconds")


def main():
    """Main app"""
    st.title("⚖️ Legal AI Prediction System")
    st.markdown("Advanced machine learning system for predicting legal case outcomes")
    
    engine = load_engine()
    display_metrics_sidebar()
    
    st.markdown("## 📋 Input Case Document")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        analysis_mode = st.radio(
            "Analysis Mode",
            ["Full Analysis", "Error Checking Only"],
            horizontal=True,
            help="Choose between full prediction or just error checking"
        )
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        case_title = st.text_input(
            "Case Title",
            placeholder="e.g., Black v Example Pty Ltd FCA 100",
            help="Enter the case title/citation"
        )
    
    with col2:
        input_method = st.radio("Input Method", ["Text Input", "Upload CSV"])
    
    if input_method == "Text Input":
        case_text = st.text_area(
            "Case Text",
            placeholder="Paste the full case judgment text here...",
            height=200,
            help="Enter the complete case judgment text"
        )
        cases_to_process = [{"title": case_title, "text": case_text}] if case_text and case_title else []
        
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=['csv'],
            help="CSV should have 'case_title' and 'case_text' columns"
        )
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Loaded {len(df)} cases from CSV")
                
                with st.expander("📄 Preview CSV Data"):
                    st.dataframe(df.head())
                
                if 'case_title' in df.columns and 'case_text' in df.columns:
                    cases_to_process = [
                        {"title": row['case_title'], "text": row['case_text']}
                        for _, row in df.iterrows()
                    ]
                else:
                    st.error("❌ CSV must have 'case_title' and 'case_text' columns")
                    cases_to_process = []
            except Exception as e:
                st.error(f"Error reading CSV: {str(e)}")
                cases_to_process = []
        else:
            cases_to_process = []
    
    col1, col2 = st.columns(2)
    
    with col1:
        analyze_button = st.button("🚀 Analyze Document", width='stretch', type="primary")
    
    with col2:
        check_errors_button = st.button("⚠️ Check Errors Only", width='stretch')
    
    if analyze_button or check_errors_button:
        if not cases_to_process:
            st.error("Please enter case information or upload a CSV file")
        else:
            for idx, case_data in enumerate(cases_to_process):
                if len(cases_to_process) > 1:
                    st.markdown(f"---")
                    st.markdown(f"## Case {idx + 1}: {case_data['title']}")
                
                with st.spinner("Processing... 🔍"):
                    start_time = time.time()
                    try:
                        if check_errors_button or analysis_mode == "Error Checking Only":
                            error_results = engine.detect_legal_errors(case_data['text'])
                            display_error_check_results(error_results)
                        else:
                            result = engine.predict(case_data['title'], case_data['text'])
                            runtime = time.time() - start_time
                            
                            add_to_history(result)
                            display_prediction_results(result, runtime)
                            
                            if st.checkbox(f"Save prediction to file (Case {idx + 1})", key=f"save_{idx}"):
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                filename = f"prediction_{timestamp}.json"
                                with open(filename, 'w') as f:
                                    clean_result = {k: v for k, v in result.items() 
                                                  if k != 'explanation' or isinstance(v, str)}
                                    json.dump(clean_result, f, indent=2)
                                st.success(f"✅ Prediction saved to {filename}")
                    
                    except Exception as e:
                        st.error(f"Error during processing: {str(e)}")
                        st.info("Please check that all required model files are present.")
    
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; font-size: 12px;'>
        Legal AI Prediction System | Advanced Machine Learning for Legal Analytics
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
