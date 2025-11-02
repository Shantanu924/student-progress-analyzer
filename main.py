
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import os
from datetime import datetime

from utils.data_loader import load_data, validate_data, preprocess_data
from utils.analyzer import calculate_z_scores, flag_anomalies, compute_metrics, get_suspicious_records
from utils.visualizer import (
    plot_completion_time_distribution,
    plot_avg_completion_by_task,
    plot_completion_timeline,
    plot_suspicious_students,
    plot_completion_heatmap,
    plot_score_distribution,
    plot_time_vs_score_scatter,
    create_summary_table
)
from utils.export import generate_txt_report, generate_pdf_report

# Page configuration
st.set_page_config(
    page_title="Course Progress Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme (applied via config.toml)
st.markdown("""
<style>
    .main {
        padding: 0rem 0.5rem;
    }
    .metric-card {
        background-color: #2A2A2A;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #00ADB5;
    }
    .alert-metric {
        border-left: 4px solid #FF6B6B;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_process_data(file):
    """Load, validate, and preprocess data."""
    try:
        df = load_data(file)
        df, warnings = validate_data(df)
        df = calculate_z_scores(df)
        df = preprocess_data(df)
        df = flag_anomalies(df)
        metrics = compute_metrics(df)
        return df, metrics, warnings
    except Exception as e:
        return None, None, [str(e)]


def format_metric_value(value, metric_type):
    """Format metric value based on type."""
    if isinstance(value, (int, np.integer)):
        return str(value)
    elif isinstance(value, (float, np.floating)):
        if 'percentage' in metric_type.lower() or 'score' in metric_type.lower():
            return f"{value:.1f}%"
        elif 'time' in metric_type.lower():
            return f"{value:.2f}h"
        else:
            return f"{value:.2f}"
    return str(value)


# ===== HEADER SECTION =====
st.markdown("# 📊 Course Progress Analyzer")
st.markdown("*Detect anomalies and visualize student progress patterns*")
st.divider()


# ===== SIDEBAR FILE UPLOAD =====
st.sidebar.header("📁 Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload course progress data (CSV or XLSX)",
    type=['csv', 'xlsx'],
    help="File should contain: student_id, student_name, task_id, task_name, completion_date, completion_time_hours, completion_percentage"
)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
    st.session_state.metrics = None
    st.session_state.warnings = []

if uploaded_file is not None:
    st.sidebar.info(f"📄 File: {uploaded_file.name}")
    st.sidebar.info(f"📊 Size: {uploaded_file.size:,} bytes")

    # Load and process data
    df, metrics, warnings = load_and_process_data(uploaded_file)

    if df is not None:
        st.session_state.df = df
        st.session_state.metrics = metrics
        st.session_state.warnings = warnings

        st.sidebar.success(f"✓ Loaded {len(df)} records")

        # Show warnings if any
        if warnings:
            st.sidebar.warning("⚠️ Data Warnings:")
            for warning in warnings:
                st.sidebar.caption(f"• {warning}")
    else:
        st.error(f"❌ Error loading file: {warnings[0] if warnings else 'Unknown error'}")


# ===== MAIN CONTENT =====
if st.session_state.df is None:
    st.info("👆 Please upload a data file to begin analysis", icon="ℹ️")
else:
    df = st.session_state.df
    metrics = st.session_state.metrics

    # ===== KEY METRICS DASHBOARD =====
    st.markdown("### 📈 Key Metrics Dashboard")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label="Total Students",
            value=metrics['total_students'],
            delta=None
        )
    with col2:
        st.metric(
            label="Total Tasks",
            value=metrics['total_tasks'],
            delta=None
        )
    with col3:
        quality_score = metrics['data_quality_score']
        st.metric(
            label="Data Quality Score",
            value=f"{quality_score:.1f}%",
            delta="Excellent" if quality_score >= 85 else "Good" if quality_score >= 70 else "Fair"
        )

    col4, col5, col6 = st.columns(3)
    with col4:
        st.metric(
            label="Avg Completion Time",
            value=f"{metrics['avg_completion_time_overall']:.2f}h",
            delta=None
        )
    with col5:
        st.metric(
            label="Avg Completion Score",
            value=f"{metrics['avg_completion_score_overall']:.1f}%",
            delta=None
        )
    with col6:
        suspicious_count = metrics['suspicious_count']
        suspicious_pct = metrics['suspicious_percentage']
        if suspicious_count > 0:
            st.metric(
                label="🚨 Suspicious Records",
                value=f"{suspicious_count} ({suspicious_pct:.1f}%)",
                delta="⚠️ Review required"
            )
        else:
            st.metric(
                label="Suspicious Records",
                value=f"{suspicious_count}",
                delta="✓ Clean"
            )

    st.divider()

    # ===== TABBED INTERFACE =====
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Summary Statistics",
        "🚨 Anomaly Detection",
        "👥 Student Analysis",
        "📈 Visualizations",
        "📋 Detailed Data"
    ])

    # ===== TAB 1: SUMMARY STATISTICS =====
    with tab1:
        st.markdown("#### Summary Table")
        summary_table = create_summary_table(metrics)
        st.dataframe(summary_table, use_container_width=True, hide_index=True)

        st.markdown("#### Key Insights")
        col_insight1, col_insight2 = st.columns(2)

        with col_insight1:
            st.markdown("**Time Analysis**")
            avg_time = metrics['avg_completion_time_overall']
            min_time = metrics['min_completion_time']
            max_time = metrics['max_completion_time']
            st.info(
                f"Average completion time is **{avg_time:.2f} hours** per task.\n\n"
                f"Range: {min_time:.2f}h - {max_time:.2f}h"
            )

        with col_insight2:
            st.markdown("**Score Analysis**")
            avg_score = metrics['avg_completion_score_overall']
            st.info(
                f"Average completion score is **{avg_score:.1f}%**.\n\n"
                f"Higher scores generally indicate stronger performance."
            )

        st.markdown("#### Data Quality")
        if metrics['data_quality_score'] >= 85:
            st.success("✓ Data quality is EXCELLENT. Analysis is highly reliable.")
        elif metrics['data_quality_score'] >= 70:
            st.info("◐ Data quality is GOOD. Minor issues present but analysis remains reliable.")
        elif metrics['data_quality_score'] >= 50:
            st.warning("⚠️ Data quality is FAIR. Some concerns; recommend data review.")
        else:
            st.error("✗ Data quality is POOR. Recommend thorough data audit before decisions.")

    # ===== TAB 2: ANOMALY DETECTION =====
    with tab2:
        if metrics['suspicious_count'] > 0:
            st.markdown("#### 🚨 Suspicious Records Overview")
            suspicious_records = get_suspicious_records(df)

            if not suspicious_records.empty:
                # Summary statistics
                st.markdown(f"Found **{len(suspicious_records)}** suspicious entries "
                          f"({metrics['suspicious_percentage']:.1f}% of total submissions)")

                # Group by student for summary
                student_summary = suspicious_records.groupby('student_name').agg({
                    'anomaly_flag_count': 'sum',
                    'student_id': 'first'
                }).sort_values('anomaly_flag_count', ascending=False)

                st.markdown("#### Students with Anomalies")
                for student_name, data in student_summary.iterrows():
                    with st.expander(f"👤 {student_name} ({data['anomaly_flag_count']} total flags)"):
                        student_records = suspicious_records[suspicious_records['student_name'] == student_name]
                        for _, record in student_records.iterrows():
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Task", record['task_name'])
                            with col2:
                                st.metric("Time", f"{record['completion_time_hours']:.2f}h")
                            with col3:
                                st.metric("Score", f"{record['completion_percentage']:.1f}%")

                            st.markdown("**Anomaly Flags:**")
                            for flag in record['anomaly_flags']:
                                if "fast" in flag.lower():
                                    st.warning(f"🟠 {flag}")
                                elif "slow" in flag.lower():
                                    st.info(f"🔵 {flag}")
                                else:
                                    st.error(f"🔴 {flag}")
                            st.divider()
        else:
            st.success("✓ No suspicious records detected in the dataset!", icon="✓")

        st.divider()

        st.markdown("#### 📖 Current Anomaly Detection Methods")

        with st.expander("Task-Specific Deadline Analysis", expanded=True):
            st.markdown("""
            **How it works:**
            - Each task type has realistic minimum and maximum completion times
            - Based on actual data analysis from course_progress.xlsx
            - Flags completions outside reasonable ranges for that specific task

            **Task Deadlines:**
            - **Course Orientation:** 2-120 minutes
            - **Python Basics/File Handling:** 5-360 minutes
            - **Data Structures/Functions:** 5-720 minutes
            - **Libraries & APIs/Problem Solving:** 15-960 minutes
            - **Project Setup:** 30-1440 minutes
            - **Final Project:** 60-2880 minutes
            """)

        with st.expander("Score-Time Relationship Analysis", expanded=False):
            st.markdown("""
            **How it works:**
            - Analyzes relationship between time invested and scores achieved
            - Flags suspicious patterns like perfect scores with extremely fast times
            - Identifies quality-effort mismatches

            **Examples:**
            - Perfect scores (100%) completed in extremely short times
            - Very low scores (<20%) despite excessive time investment
            """)

        with st.expander("Behavioral Pattern Detection", expanded=False):
            st.markdown("""
            **How it works:**
            - Detects unusual submission patterns
            - Identifies batch submissions (multiple tasks same minute)

            **Examples:**
            - Multiple tasks submitted in the exact same minute
            - Unusual timing patterns across a student's work
            """)

    # ===== TAB 3: STUDENT ANALYSIS =====
    with tab3:
        st.markdown("#### 👥 Individual Student Analysis")
        st.markdown("Select a student to view their detailed anomaly analysis:")

        # Get all students
        all_students = sorted(df['student_name'].unique())
        selected_student = st.selectbox("Choose Student", all_students)

        if selected_student:
            # Filter data for selected student
            student_df = df[df['student_name'] == selected_student].copy()
            student_id = student_df['student_id'].iloc[0]

            # Student overview
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Student ID", student_id)
            with col2:
                st.metric("Total Tasks", len(student_df))
            with col3:
                suspicious_count = student_df['is_suspicious'].sum()
                st.metric("Suspicious Tasks", suspicious_count)
            with col4:
                avg_time = student_df['completion_time_hours'].mean()
                st.metric("Avg Time per Task", f"{avg_time:.2f}h")

            st.divider()

            # Task completion overview
            st.markdown("##### 📋 Task Completion Overview")
            task_overview = student_df[['task_name', 'completion_time_hours', 'completion_percentage', 'is_suspicious']].copy()
            task_overview.columns = ['Task', 'Time (hours)', 'Score (%)', 'Suspicious']
            st.dataframe(task_overview, use_container_width=True)

            # Anomalies for this student
            student_suspicious = student_df[student_df['is_suspicious']]
            if not student_suspicious.empty:
                st.markdown("##### 🚨 Detected Anomalies")
                for _, record in student_suspicious.iterrows():
                    with st.expander(f"⚠️ {record['task_name']} - {record['completion_time_hours']:.2f}h, {record['completion_percentage']:.1f}%"):
                        st.markdown("**Anomaly Details:**")
                        for flag in record['anomaly_flags']:
                            if "fast" in flag.lower():
                                st.warning(f"🟠 {flag}")
                            elif "slow" in flag.lower():
                                st.info(f"🔵 {flag}")
                            else:
                                st.error(f"🔴 {flag}")

                        # Show expected vs actual
                        task_name = record['task_name']
                        actual_time = record['completion_time_hours']
                        TASK_DEADLINES = {
                            'Course Orientation': {'min': 0.033, 'max': 2.0},
                            'Python Basics': {'min': 0.083, 'max': 6.0},
                            'Data Structures': {'min': 0.083, 'max': 12.0},
                            'Functions & Modules': {'min': 0.083, 'max': 12.0},
                            'File Handling': {'min': 0.083, 'max': 8.0},
                            'Libraries & APIs': {'min': 0.25, 'max': 16.0},
                            'Problem Solving': {'min': 0.25, 'max': 16.0},
                            'Project Setup': {'min': 0.5, 'max': 24.0},
                            'Final Project': {'min': 1.0, 'max': 48.0},
                        }

                        expected = TASK_DEADLINES.get(task_name, {'min': 0.25, 'max': 8.0})
                        st.info(f"**Expected time range for {task_name}:** {expected['min']:.2f}h - {expected['max']:.1f}h")
                        st.info(f"**Actual time:** {actual_time:.2f}h")
            else:
                st.success(f"✅ No anomalies detected for {selected_student}")

            st.divider()

            # Student performance charts
            st.markdown("##### 📊 Student Performance Charts")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Time per Task**")
                time_data = student_df[['task_name', 'completion_time_hours']].copy()
                time_data.columns = ['Task', 'Hours']
                st.bar_chart(time_data.set_index('Task'))

            with col2:
                st.markdown("**Score per Task**")
                score_data = student_df[['task_name', 'completion_percentage']].copy()
                score_data.columns = ['Task', 'Score']
                st.bar_chart(score_data.set_index('Task'))

    # ===== TAB 3: VISUALIZATIONS =====
    with tab3:
        st.markdown("#### ⏱️ Time-Based Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Completion Time Distribution**")
            fig_time_dist = plot_completion_time_distribution(df)
            st.plotly_chart(fig_time_dist, use_container_width=True)

        with col2:
            st.markdown("**Average Time per Task**")
            fig_avg_task = plot_avg_completion_by_task(metrics)
            st.plotly_chart(fig_avg_task, use_container_width=True)

        st.markdown("**Completion Timeline**")
        fig_timeline = plot_completion_timeline(df)
        st.plotly_chart(fig_timeline, use_container_width=True)

        st.markdown("**Task Completion Heatmap**")
        fig_heatmap = plot_completion_heatmap(df)
        st.pyplot(fig_heatmap, use_container_width=True)

        st.divider()
        st.markdown("#### 📊 Score-Based Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Score Distribution by Student**")
            fig_score_dist = plot_score_distribution(df)
            st.plotly_chart(fig_score_dist, use_container_width=True)

        with col2:
            st.markdown("**Time vs Score Relationship**")
            fig_scatter = plot_time_vs_score_scatter(df)
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.divider()
        st.markdown("#### 🚨 Anomaly Summary")
        fig_suspicious = plot_suspicious_students(df)
        st.plotly_chart(fig_suspicious, use_container_width=True)

    # ===== TAB 4: DETAILED DATA =====
    with tab4:
        st.markdown("#### Full Dataset")

        # Add highlighting option
        col1, col2 = st.columns([3, 1])
        with col1:
            show_suspicious_only = st.checkbox("Show suspicious records only", value=False)
        with col2:
            if st.button("🔄 Refresh"):
                st.rerun()

        if show_suspicious_only:
            display_df = df[df['is_suspicious']].copy()
            st.info(f"Showing {len(display_df)} suspicious records")
        else:
            display_df = df.copy()

        # Select columns to display
        display_columns = [
            'student_id', 'student_name', 'task_id', 'task_name',
            'completion_date', 'completion_time_hours', 'completion_percentage',
            'is_suspicious', 'anomaly_flag_count'
        ]

        # Filter available columns
        available_columns = [col for col in display_columns if col in display_df.columns]
        display_df_subset = display_df[available_columns].copy()

        st.dataframe(display_df_subset, use_container_width=True, height=400)

        # Provide download option
        csv_buffer = BytesIO()
        display_df_subset.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        st.download_button(
            label="⬇️ Download Data as CSV",
            data=csv_buffer.getvalue(),
            file_name=f"course_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    st.divider()

    # ===== EXPORT SECTION =====
    st.markdown("### 📄 Export Reports")

    export_col1, export_col2 = st.columns(2)

    with export_col1:
        if st.button("📝 Export as TXT Report", use_container_width=True):
            try:
                txt_path = generate_txt_report(df, metrics)
                with open(txt_path, 'r') as f:
                    txt_content = f.read()

                st.download_button(
                    label="⬇️ Download TXT Report",
                    data=txt_content,
                    file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
                st.success("✓ TXT report generated successfully!")
            except Exception as e:
                st.error(f"Error generating TXT report: {str(e)}")

    with export_col2:
        if st.button("📕 Export as PDF Report", use_container_width=True):
            try:
                pdf_path = generate_pdf_report(df, metrics)
                with open(pdf_path, 'rb') as f:
                    pdf_content = f.read()

                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_content,
                    file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
                st.success("✓ PDF report generated successfully!")
            except Exception as e:
                st.error(f"Error generating PDF report: {str(e)}")

# ===== FOOTER =====
st.divider()
st.markdown("""
<div style='text-align: center; color: #888; font-size: 0.85rem; padding: 2rem 0;'>
    <p>Powered by <a href='https://streamlit.io' target='_blank'>Streamlit</a> |
    Course Progress Analyzer v1.0.0</p>
    <p><a href='https://github.com' target='_blank'>Repository</a></p>
</div>
""", unsafe_allow_html=True)
