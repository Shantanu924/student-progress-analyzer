
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Theme colors
DARK_BG = '#1E1E1E'
ACCENT_COLOR = '#00ADB5'
TEXT_COLOR = '#FFFFFF'
ALERT_RED = '#FF6B6B'
GOLD_WARNING = '#FFD93D'
SECONDARY_BG = '#2A2A2A'


def _get_dark_template() -> Dict:
    """Get dark theme configuration for Plotly charts."""
    return {
        'plot_bgcolor': DARK_BG,
        'paper_bgcolor': DARK_BG,
        'font': {'color': TEXT_COLOR, 'family': 'Arial, sans-serif'},
        'xaxis': {'gridcolor': SECONDARY_BG, 'showgrid': True},
        'yaxis': {'gridcolor': SECONDARY_BG, 'showgrid': True},
    }


def plot_completion_time_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Create box plot of completion times by student.
    Args:
        df: Preprocessed DataFrame
    Returns:
        go.Figure: Plotly box plot showing distribution of completion times per student
    """
    fig = go.Figure()

    # Get unique students sorted
    students = sorted(df['student_id'].unique())

    for student in students:
        student_data = df[df['student_id'] == student]
        student_name = student_data['student_name'].iloc[0]

        fig.add_trace(go.Box(
            y=student_data['completion_time_hours'],
            name=student_name,
            boxmean='sd',
            marker=dict(color=ACCENT_COLOR),
        ))

    # Highlight suspicious outliers if present
    suspicious_data = df[df['is_suspicious']]
    if not suspicious_data.empty:
        fig.add_trace(go.Scatter(
            x=suspicious_data['student_name'],
            y=suspicious_data['completion_time_hours'],
            mode='markers',
            name='Suspicious',
            marker=dict(color=ALERT_RED, size=10, symbol='diamond'),
            showlegend=True
        ))

    fig.update_layout(
        title='Completion Time Distribution by Student (Hours)',
        yaxis_title='Completion Time (Hours)',
        xaxis_title='Student',
        height=500,
        hovermode='closest',
        **_get_dark_template()
    )

    logger.info("Completion time distribution chart created")
    return fig


def plot_avg_completion_by_task(metrics: Dict) -> go.Figure:
    """
    Create bar chart of average completion time per task.
    Args:
        metrics: Metrics dictionary from analyzer
    Returns:
        go.Figure: Plotly bar chart
    """
    task_times = metrics['avg_completion_time_per_task']
    tasks = sorted(task_times.keys())
    times = [task_times[task] for task in tasks]

    fig = go.Figure(data=[
        go.Bar(
            x=tasks,
            y=times,
            marker=dict(color=ACCENT_COLOR),
            text=[f'{t:.1f}h' for t in times],
            textposition='auto',
        )
    ])

    fig.update_layout(
        title='Average Completion Time per Task',
        xaxis_title='Task',
        yaxis_title='Average Time (Hours)',
        height=400,
        **_get_dark_template()
    )

    logger.info("Average completion by task chart created")
    return fig


def plot_completion_timeline(df: pd.DataFrame) -> go.Figure:
    """
    Create line chart showing cumulative task completion over time.

    Args:
        df: Preprocessed DataFrame

    Returns:
        go.Figure: Plotly line chart with one line per student
    """
    fig = go.Figure()

    students = sorted(df['student_id'].unique())

    for student in students:
        student_data = df[df['student_id'] == student].sort_values('completion_date')
        student_name = student_data['student_name'].iloc[0]

        # Calculate cumulative tasks
        cumulative = list(range(1, len(student_data) + 1))

        fig.add_trace(go.Scatter(
            x=student_data['completion_date'],
            y=cumulative,
            mode='lines+markers',
            name=student_name,
            hovertemplate=f'<b>{student_name}</b><br>Date: %{{x|%Y-%m-%d}}<br>Tasks: %{{y}}<extra></extra>'
        ))

    fig.update_layout(
        title='Cumulative Task Completion Timeline',
        xaxis_title='Completion Date',
        yaxis_title='Tasks Completed',
        height=450,
        hovermode='x unified',
        **_get_dark_template()
    )

    logger.info("Completion timeline chart created")
    return fig


def plot_suspicious_students(df: pd.DataFrame) -> go.Figure:
    """
    Create horizontal bar chart of most suspicious students.

    Args:
        df: DataFrame with anomaly flags

    Returns:
        go.Figure: Plotly horizontal bar chart
    """
    suspicious = df[df['is_suspicious']].copy()

    if suspicious.empty:
        # Return empty chart with message
        fig = go.Figure()
        fig.add_annotation(
            text="No suspicious records detected",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16, color=TEXT_COLOR)
        )
        fig.update_layout(
            title='Most Suspicious Students',
            height=300,
            **_get_dark_template()
        )
        return fig

    # Group by student and count anomaly flags
    suspect_summary = suspicious.groupby('student_id').agg({
        'anomaly_flag_count': 'sum',
        'student_name': 'first'
    }).reset_index()
    suspect_summary = suspect_summary.sort_values('anomaly_flag_count', ascending=True)

    fig = go.Figure(data=[
        go.Bar(
            y=suspect_summary['student_name'],
            x=suspect_summary['anomaly_flag_count'],
            orientation='h',
            marker=dict(color=ALERT_RED),
            text=suspect_summary['anomaly_flag_count'],
            textposition='auto',
        )
    ])

    fig.update_layout(
        title='Most Suspicious Students (by Anomaly Count)',
        xaxis_title='Number of Anomaly Flags',
        yaxis_title='Student',
        height=400,
        **_get_dark_template()
    )

    logger.info("Suspicious students chart created")
    return fig


def plot_completion_heatmap(df: pd.DataFrame) -> plt.Figure:
    """
    Create heatmap of completion times (Students × Tasks).

    Args:
        df: Preprocessed DataFrame

    Returns:
        plt.Figure: Matplotlib figure with heatmap
    """
    # Pivot data: students × tasks
    pivot_data = df.pivot_table(
        index='student_name',
        columns='task_id',
        values='completion_time_hours',
        aggfunc='mean'
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SECONDARY_BG)

    im = ax.imshow(pivot_data.values, cmap='RdYlGn_r', aspect='auto')

    # Set ticks and labels
    ax.set_xticks(range(len(pivot_data.columns)))
    ax.set_yticks(range(len(pivot_data.index)))
    ax.set_xticklabels(pivot_data.columns, rotation=45, ha='right', color=TEXT_COLOR)
    ax.set_yticklabels(pivot_data.index, color=TEXT_COLOR)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Completion Time (Hours)', color=TEXT_COLOR)
    cbar.ax.tick_params(colors=TEXT_COLOR)

    # Title and labels
    ax.set_title('Task Completion Time Heatmap (Hours)', color=TEXT_COLOR, pad=20)
    ax.set_xlabel('Task', color=TEXT_COLOR)
    ax.set_ylabel('Student', color=TEXT_COLOR)

    # Add text annotations
    for i in range(len(pivot_data.index)):
        for j in range(len(pivot_data.columns)):
            value = pivot_data.values[i, j]
            if not np.isnan(value):
                text = ax.text(j, i, f'{value:.1f}',
                             ha="center", va="center", color="black", fontsize=8)

    plt.tight_layout()
    logger.info("Completion heatmap created")
    return fig


def plot_score_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Create box plot of completion scores by student.

    Args:
        df: Preprocessed DataFrame

    Returns:
        go.Figure: Plotly box plot showing score distribution
    """
    fig = go.Figure()

    students = sorted(df['student_id'].unique())

    for student in students:
        student_data = df[df['student_id'] == student]
        student_name = student_data['student_name'].iloc[0]

        fig.add_trace(go.Box(
            y=student_data['completion_percentage'],
            name=student_name,
            boxmean='sd',
            marker=dict(color=ACCENT_COLOR),
        ))

    # Highlight perfect scores in gold
    perfect_scores = df[df['completion_percentage'] == 100]
    if not perfect_scores.empty:
        fig.add_trace(go.Scatter(
            x=perfect_scores['student_name'],
            y=perfect_scores['completion_percentage'],
            mode='markers',
            name='Perfect Score (100%)',
            marker=dict(color=GOLD_WARNING, size=10, symbol='star'),
            showlegend=True
        ))

    fig.update_layout(
        title='Completion Score Distribution by Student (%)',
        yaxis_title='Completion Score (%)',
        xaxis_title='Student',
        height=500,
        hovermode='closest',
        **_get_dark_template()
    )

    logger.info("Score distribution chart created")
    return fig


def plot_time_vs_score_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Create scatter plot showing relationship between time and score.

    Args:
        df: Preprocessed DataFrame

    Returns:
        go.Figure: Plotly scatter plot
    """
    fig = go.Figure()

    # Regular submissions (not suspicious)
    normal_data = df[~df['is_suspicious']]
    fig.add_trace(go.Scatter(
        x=normal_data['completion_time_hours'],
        y=normal_data['completion_percentage'],
        mode='markers',
        name='Normal',
        marker=dict(color=ACCENT_COLOR, size=8, opacity=0.6),
        text=normal_data['student_name'],
        hovertemplate='<b>%{text}</b><br>Time: %{x:.2f}h<br>Score: %{y:.1f}%<extra></extra>'
    ))

    # Suspicious submissions highlighted
    suspicious_data = df[df['is_suspicious']]
    if not suspicious_data.empty:
        fig.add_trace(go.Scatter(
            x=suspicious_data['completion_time_hours'],
            y=suspicious_data['completion_percentage'],
            mode='markers',
            name='Suspicious',
            marker=dict(color=ALERT_RED, size=12, symbol='diamond'),
            text=suspicious_data['student_name'],
            hovertemplate='<b>%{text}</b><br>Time: %{x:.2f}h<br>Score: %{y:.1f}%<extra></extra>'
        ))

    fig.update_layout(
        title='Time vs Score Analysis (Score-Time Relationship)',
        xaxis_title='Completion Time (Hours)',
        yaxis_title='Completion Score (%)',
        height=500,
        hovermode='closest',
        **_get_dark_template()
    )

    logger.info("Time vs score scatter plot created")
    return fig


def create_summary_table(metrics: Dict) -> pd.DataFrame:
    """
    Create formatted summary table for dashboard display.

    Args:
        metrics: Metrics dictionary from analyzer

    Returns:
        pd.DataFrame: Summary table with columns: Metric Name, Value, Interpretation
    """
    summary_data = []

    # Data Quality Metrics
    summary_data.append({
        'Metric Name': 'Total Students',
        'Value': str(metrics['total_students']),
        'Interpretation': f"Number of students in dataset"
    })

    summary_data.append({
        'Metric Name': 'Total Tasks',
        'Value': str(metrics['total_tasks']),
        'Interpretation': f"Number of unique tasks"
    })

    summary_data.append({
        'Metric Name': 'Data Quality Score',
        'Value': f"{metrics['data_quality_score']:.1f}%",
        'Interpretation': f"Overall data integrity (0-100%)"
    })

    # Time Metrics
    summary_data.append({
        'Metric Name': 'Avg Completion Time',
        'Value': f"{metrics['avg_completion_time_overall']:.2f} hours",
        'Interpretation': f"Average time per task across all submissions"
    })

    summary_data.append({
        'Metric Name': 'Min/Max Time',
        'Value': f"{metrics['min_completion_time']:.2f} - {metrics['max_completion_time']:.2f} hours",
        'Interpretation': f"Range of completion times"
    })

    # Score Metrics
    summary_data.append({
        'Metric Name': 'Avg Completion Score',
        'Value': f"{metrics['avg_completion_score_overall']:.1f}%",
        'Interpretation': f"Average score across all submissions"
    })

    # Anomaly Metrics
    summary_data.append({
        'Metric Name': 'Suspicious Records',
        'Value': f"{metrics['suspicious_count']} ({metrics['suspicious_percentage']:.1f}%)",
        'Interpretation': f"Records with anomaly flags detected"
    })

    summary_df = pd.DataFrame(summary_data)
    logger.info("Summary table created")
    return summary_df
