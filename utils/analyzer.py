
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_z_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Calculate Z-scores for time grouped by student
    df['z_score_time'] = df.groupby('student_id')['completion_time_hours'].transform(
        lambda x: np.abs(stats.zscore(x, nan_policy='omit'))
    )

    # Calculate Z-scores for completion percentage grouped by student
    df['z_score_score'] = df.groupby('student_id')['completion_percentage'].transform(
        lambda x: np.abs(stats.zscore(x, nan_policy='omit'))
    )

    # Handle NaN values (e.g., when std_dev is 0)
    df['z_score_time'] = df['z_score_time'].fillna(0)
    df['z_score_score'] = df['z_score_score'].fillna(0)

    logger.info("Z-scores calculated")
    return df


def calculate_iqr_bounds(df: pd.DataFrame) -> Dict[str, Dict[str, Tuple[float, float]]]:
    
    iqr_bounds = {}

    for student_id in df['student_id'].unique():
        student_data = df[df['student_id'] == student_id]

        # Time-based IQR
        time_q1 = student_data['completion_time_hours'].quantile(0.25)
        time_q3 = student_data['completion_time_hours'].quantile(0.75)
        time_iqr = time_q3 - time_q1
        time_lower = time_q1 - 1.5 * time_iqr
        time_upper = time_q3 + 1.5 * time_iqr

        # Score-based IQR
        score_q1 = student_data['completion_percentage'].quantile(0.25)
        score_q3 = student_data['completion_percentage'].quantile(0.75)
        score_iqr = score_q3 - score_q1
        score_lower = score_q1 - 1.5 * score_iqr
        score_upper = score_q3 + 1.5 * score_iqr

        iqr_bounds[student_id] = {
            'time': (time_lower, time_upper),
            'score': (score_lower, score_upper)
        }

    logger.info(f"IQR bounds calculated for {len(iqr_bounds)} students")
    return iqr_bounds


def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and flag anomalies using realistic course deadlines.

    Based on course_progress.xlsx analysis:
    - Course Orientation: 15-30 min (median: ~0.5h)
    - Python Basics/File Handling: 30-60 min (median: ~1-2h)
    - Data Structures/Functions: 1-2 hours (median: ~2-3h)
    - Libraries & APIs/Problem Solving: 2-4 hours (median: ~3-4h)
    - Project Setup/Final Project: 4-8 hours (median: ~4-6h)

    Flags suspicious patterns that violate reasonable learning time expectations.
    """
    df = df.copy()

    # Initialize columns
    df['anomaly_flags'] = df.apply(lambda x: [], axis=1)
    df['anomaly_flag_count'] = 0

    # Task-specific reasonable time limits (more lenient, based on actual student patterns)
    TASK_DEADLINES = {
        'Course Orientation': {'min': 0.033, 'max': 2.0},    # 2-120 min (very flexible)
        'Python Basics': {'min': 0.083, 'max': 6.0},         # 5 min-6 hours (very flexible)
        'Data Structures': {'min': 0.083, 'max': 12.0},      # 5 min-12 hours (very flexible)
        'Functions & Modules': {'min': 0.083, 'max': 12.0},  # 5 min-12 hours (very flexible)
        'File Handling': {'min': 0.083, 'max': 8.0},         # 5 min-8 hours (very flexible)
        'Libraries & APIs': {'min': 0.25, 'max': 16.0},      # 15 min-16 hours (very flexible)
        'Problem Solving': {'min': 0.25, 'max': 16.0},       # 15 min-16 hours (very flexible)
        'Project Setup': {'min': 0.5, 'max': 24.0},          # 30 min-24 hours (very flexible)
        'Final Project': {'min': 1.0, 'max': 48.0},          # 1-48 hours (very flexible)
    }

    # Iterate through rows and check for deadline violations
    for idx, row in df.iterrows():
        flags = []
        student_id = row['student_id']
        task_name = row['task_name']
        task_time = row['completion_time_hours']
        task_score = row['completion_percentage']

        # Get task-specific deadline
        task_deadline = TASK_DEADLINES.get(task_name, {'min': 0.25, 'max': 8.0})  # Default

        # === TIME-BASED ANOMALIES ===

        # 1. Too fast for the task type (unrealistic speed learning)
        if task_time < task_deadline['min']:
            flags.append(f"Too fast for {task_name} (<{task_deadline['min']:.1f}h minimum)")

        # 2. Too slow for the task type (unrealistic delay)
        elif task_time > task_deadline['max']:
            flags.append(f"Too slow for {task_name} (>{task_deadline['max']:.1f}h maximum)")

        # === SCORE-TIME ANOMALIES ===

        # 3. Perfect score with very suspiciously fast time (only extreme cases)
        if task_score == 100 and task_time < task_deadline['min'] * 0.5:
            flags.append(f"Perfect score extremely fast for {task_name}")

        # 4. Very low score with excessive time investment (only extreme cases)
        elif task_score < 20 and task_time > task_deadline['max'] * 0.8:
            flags.append(f"Very low score despite excessive time in {task_name}")

        # === BEHAVIORAL ANOMALIES ===

        # 5. Multiple tasks completed in same minute (batch submission)
        same_minute_tasks = df[(df['student_id'] == student_id) &
                              (df['completion_date'] == row['completion_date'])].shape[0]
        if same_minute_tasks > 2:  # More than 2 tasks in exact same minute
            flags.append(f"Batch submission ({same_minute_tasks} tasks same minute)")

        # Store flags and count
        df.at[idx, 'anomaly_flags'] = flags
        df.at[idx, 'anomaly_flag_count'] = len(flags)

    # Create is_suspicious column (True if any flags)
    df['is_suspicious'] = df['anomaly_flag_count'] > 0

    logger.info(f"Anomaly detection complete: {df['is_suspicious'].sum()} suspicious records out of {len(df)}")
    return df


def get_suspicious_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get filtered suspicious records sorted by severity.

    Args:
        df: DataFrame with anomaly flags

    Returns:
        pd.DataFrame: Suspicious records sorted by number of flags (descending)
        Columns: student_id, student_name, task_id, task_name, anomaly_flags,
                 completion_time_hours, completion_percentage, anomaly_flag_count
    """
    suspicious = df[df['is_suspicious']].copy()

    # Sort by number of flags (most suspicious first)
    suspicious = suspicious.sort_values('anomaly_flag_count', ascending=False)

    # Select relevant columns
    columns_to_return = [
        'student_id', 'student_name', 'task_id', 'task_name',
        'anomaly_flags', 'completion_time_hours', 'completion_percentage',
        'anomaly_flag_count'
    ]

    return suspicious[columns_to_return]


def compute_metrics(df: pd.DataFrame) -> Dict:
    """
    Compute comprehensive metrics for analysis dashboard.

    Args:
        df: Analyzed DataFrame with anomaly flags

    Returns:
        Dict with metrics organized by category:
        - TIME_METRICS: avg/min/max completion times
        - SCORE_METRICS: avg completion scores
        - OVERALL_METRICS: completion rates, quality scores
    """
    metrics = {}

    # === TIME METRICS ===
    metrics['avg_completion_time_overall'] = df['completion_time_hours'].mean()
    metrics['avg_completion_time_per_task'] = df.groupby('task_id')['completion_time_hours'].mean().to_dict()
    metrics['avg_completion_time_per_student'] = df.groupby('student_id')['completion_time_hours'].mean().to_dict()
    metrics['min_completion_time'] = df['completion_time_hours'].min()
    metrics['max_completion_time'] = df['completion_time_hours'].max()

    # === SCORE METRICS ===
    metrics['avg_completion_score_overall'] = df['completion_percentage'].mean()
    metrics['avg_completion_score_per_task'] = df.groupby('task_id')['completion_percentage'].mean().to_dict()
    metrics['avg_completion_score_per_student'] = df.groupby('student_id')['completion_percentage'].mean().to_dict()

    # === OVERALL METRICS ===
    metrics['total_students'] = df['student_id'].nunique()
    metrics['total_tasks'] = df['task_id'].nunique()
    metrics['suspicious_count'] = df['is_suspicious'].sum()
    metrics['suspicious_percentage'] = (metrics['suspicious_count'] / len(df)) * 100 if len(df) > 0 else 0

    # Data Quality Score (0-100)
    # Based on: no missing values, valid ranges, consistency
    quality_score = 100
    if df.isnull().sum().sum() > 0:
        quality_score -= 10
    if (df['completion_percentage'] < 0).sum() > 0 or (df['completion_percentage'] > 100).sum() > 0:
        quality_score -= 15
    if (df['completion_time_hours'] <= 0).sum() > 0:
        quality_score -= 15
    if metrics['suspicious_count'] > 0:
        quality_score -= min(20, metrics['suspicious_count'] * 2)

    metrics['data_quality_score'] = max(0, quality_score)
    metrics['completion_rate_overall'] = 100.0  # All records are complete submissions

    logger.info(f"Metrics computed: {metrics['total_students']} students, {metrics['suspicious_count']} suspicious")
    return metrics
