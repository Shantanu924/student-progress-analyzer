"""
Export module for generating TXT and PDF reports.
Creates comprehensive analysis reports from processed data.
"""

import pandas as pd
from datetime import datetime
from typing import Dict, Tuple
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_txt_report(df: pd.DataFrame, metrics: Dict, filename: str = None) -> str:
    """
    Generate text report from analysis results.

    Args:
        df: Analyzed DataFrame with anomaly flags
        metrics: Metrics dictionary from analyzer
        filename: Optional filename (uses timestamp if not provided)

    Returns:
        str: Path to generated TXT file
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.txt"

    # Ensure reports directory exists
    os.makedirs('reports', exist_ok=True)
    filepath = os.path.join('reports', filename)

    with open(filepath, 'w') as f:
        # Header
        f.write("=" * 50 + "\n")
        f.write("COURSE PROGRESS ANALYZER - REPORT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Executive Summary
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 50 + "\n")
        f.write(f"This analysis examined {metrics['total_students']} students and "
                f"{metrics['total_tasks']} tasks.\n")
        f.write(f"Data Quality Score: {metrics['data_quality_score']:.1f}%\n")
        f.write(f"Suspicious Records Detected: {metrics['suspicious_count']} "
                f"({metrics['suspicious_percentage']:.1f}%)\n\n")

        if metrics['suspicious_count'] > 0:
            f.write("⚠️  ALERT: Anomalies have been detected. See details below.\n\n")
        else:
            f.write("✓ No suspicious patterns detected in the dataset.\n\n")

        # Key Metrics
        f.write("KEY METRICS\n")
        f.write("-" * 50 + "\n")
        f.write(f"Average Completion Time: {metrics['avg_completion_time_overall']:.2f} hours\n")
        f.write(f"Min Completion Time: {metrics['min_completion_time']:.2f} hours\n")
        f.write(f"Max Completion Time: {metrics['max_completion_time']:.2f} hours\n")
        f.write(f"Average Completion Score: {metrics['avg_completion_score_overall']:.1f}%\n")
        f.write(f"Completion Rate: {metrics['completion_rate_overall']:.1f}%\n\n")

        # Per-Task Metrics
        f.write("AVERAGE TIME PER TASK\n")
        f.write("-" * 50 + "\n")
        for task_id, avg_time in sorted(metrics['avg_completion_time_per_task'].items()):
            f.write(f"  {task_id}: {avg_time:.2f} hours\n")
        f.write("\n")

        # Per-Student Metrics
        f.write("AVERAGE TIME PER STUDENT\n")
        f.write("-" * 50 + "\n")
        for student_id, avg_time in sorted(metrics['avg_completion_time_per_student'].items()):
            f.write(f"  {student_id}: {avg_time:.2f} hours\n")
        f.write("\n")

        # Suspicious Students
        if metrics['suspicious_count'] > 0:
            f.write("SUSPICIOUS STUDENTS - DETAILED FINDINGS\n")
            f.write("-" * 50 + "\n")
            suspicious = df[df['is_suspicious']].copy()
            suspicious = suspicious.sort_values('anomaly_flag_count', ascending=False)

            current_student = None
            for idx, row in suspicious.iterrows():
                if row['student_id'] != current_student:
                    current_student = row['student_id']
                    student_name = row['student_name']
                    student_suspicious = suspicious[suspicious['student_id'] == current_student]
                    total_flags = student_suspicious['anomaly_flag_count'].sum()
                    f.write(f"\n👤 {student_name} ({current_student})\n")
                    f.write(f"   Total Anomaly Flags: {total_flags}\n")

                f.write(f"   - Task {row['task_id']}: {' | '.join(row['anomaly_flags'])}\n")
                f.write(f"     Time: {row['completion_time_hours']:.2f}h, Score: {row['completion_percentage']:.1f}%\n")
            f.write("\n")

        # Methodology
        f.write("METHODOLOGY\n")
        f.write("-" * 50 + "\n")
        f.write("This analysis employs multiple anomaly detection methods:\n\n")

        f.write("1. Z-SCORE ANALYSIS\n")
        f.write("   Flags values that deviate >3 standard deviations from student mean.\n")
        f.write("   Applied to both completion time and scores.\n\n")

        f.write("2. IQR (INTERQUARTILE RANGE) METHOD\n")
        f.write("   Identifies outliers outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR].\n")
        f.write("   Used for time-based and score-based outlier detection.\n\n")

        f.write("3. BEHAVIORAL ANOMALY DETECTION\n")
        f.write("   - Impossibly fast completion (<6 minutes)\n")
        f.write("   - Out-of-order task completion\n")
        f.write("   - Multiple tasks on same day (>10)\n")
        f.write("   - Perfect scores on all tasks (fraud indicator)\n")
        f.write("   - High score with minimal effort (copy-paste pattern)\n")
        f.write("   - Low score despite high effort (quality mismatch)\n\n")

        # Data Quality Assessment
        f.write("DATA QUALITY ASSESSMENT\n")
        f.write("-" * 50 + "\n")
        f.write(f"Quality Score: {metrics['data_quality_score']:.1f}/100\n")
        f.write(f"Missing Values: {df.isnull().sum().sum()}\n")
        f.write(f"Total Records: {len(df)}\n")
        f.write(f"Total Students: {metrics['total_students']}\n")
        f.write(f"Total Tasks: {metrics['total_tasks']}\n\n")

        if metrics['data_quality_score'] >= 85:
            f.write("✓ Data quality is EXCELLENT. Analysis is highly reliable.\n")
        elif metrics['data_quality_score'] >= 70:
            f.write("◐ Data quality is GOOD. Minor issues present but analysis remains reliable.\n")
        elif metrics['data_quality_score'] >= 50:
            f.write("⚠ Data quality is FAIR. Some concerns; recommend data review.\n")
        else:
            f.write("✗ Data quality is POOR. Recommend thorough data audit before decisions.\n")

        f.write("\n" + "=" * 50 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 50 + "\n")

    logger.info(f"TXT report generated: {filepath}")
    return filepath


def generate_pdf_report(df: pd.DataFrame, metrics: Dict, filename: str = None) -> str:
    """
    Generate PDF report from analysis results.

    Uses reportlab for PDF generation.

    Args:
        df: Analyzed DataFrame with anomaly flags
        metrics: Metrics dictionary from analyzer
        filename: Optional filename (uses timestamp if not provided)

    Returns:
        str: Path to generated PDF file
    """
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.pdf"

    # Ensure reports directory exists
    os.makedirs('reports', exist_ok=True)
    filepath = os.path.join('reports', filename)

    # Create PDF
    doc = SimpleDocTemplate(filepath, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()

    # Define custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#00ADB5'),
        spaceAfter=12,
        alignment=TA_CENTER
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#00ADB5'),
        spaceAfter=10,
        spaceBefore=10
    )

    # Title Page
    story.append(Paragraph("Course Progress Analyzer", title_style))
    story.append(Paragraph("Analysis Report", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(PageBreak())

    # Executive Summary
    story.append(Paragraph("Executive Summary", heading_style))
    summary_text = (f"This analysis examined {metrics['total_students']} students completing "
                   f"{metrics['total_tasks']} tasks. The data quality score is {metrics['data_quality_score']:.1f}/100. "
                   f"{metrics['suspicious_count']} suspicious records were detected "
                   f"({metrics['suspicious_percentage']:.1f}% of total submissions).")
    story.append(Paragraph(summary_text, styles['Normal']))
    story.append(Spacer(1, 0.2*inch))

    # Key Metrics Table
    story.append(Paragraph("Key Metrics", heading_style))
    metrics_data = [
        ['Metric', 'Value'],
        ['Total Students', str(metrics['total_students'])],
        ['Total Tasks', str(metrics['total_tasks'])],
        ['Avg Completion Time', f"{metrics['avg_completion_time_overall']:.2f} hours"],
        ['Avg Completion Score', f"{metrics['avg_completion_score_overall']:.1f}%"],
        ['Data Quality Score', f"{metrics['data_quality_score']:.1f}%"],
        ['Suspicious Records', f"{metrics['suspicious_count']} ({metrics['suspicious_percentage']:.1f}%)"],
    ]

    metrics_table = Table(metrics_data, colWidths=[3*inch, 2*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#00ADB5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F0F0F0')])
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.3*inch))

    # Suspicious Findings
    if metrics['suspicious_count'] > 0:
        story.append(PageBreak())
        story.append(Paragraph("Suspicious Findings", heading_style))
        suspicious = df[df['is_suspicious']].copy()
        suspicious = suspicious.sort_values('anomaly_flag_count', ascending=False)

        # Create summary by student
        suspect_data = [['Student', 'Task', 'Anomaly Flags']]
        for idx, row in suspicious.head(20).iterrows():  # Limit to first 20 for readability
            flags_text = '; '.join(row['anomaly_flags'][:2])  # First 2 flags
            if len(row['anomaly_flags']) > 2:
                flags_text += f'; ... +{len(row["anomaly_flags"])-2} more'
            suspect_data.append([
                row['student_name'],
                row['task_id'],
                flags_text
            ])

        suspect_table = Table(suspect_data, colWidths=[1.5*inch, 1*inch, 2.5*inch])
        suspect_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#FF6B6B')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#FFF0F0')])
        ]))
        story.append(suspect_table)
        story.append(Spacer(1, 0.3*inch))

    # Methodology
    story.append(PageBreak())
    story.append(Paragraph("Methodology", heading_style))
    methodology_text = (
        "This analysis uses three complementary anomaly detection approaches:<br/><br/>"
        "<b>1. Z-Score Analysis:</b> Flags values deviating >3 standard deviations from student mean.<br/><br/>"
        "<b>2. IQR Method:</b> Identifies outliers outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR] ranges.<br/><br/>"
        "<b>3. Behavioral Detection:</b> Catches impossible patterns like tasks completed in 6 minutes with perfect scores, "
        "out-of-order completions, and quality-effort mismatches.<br/><br/>"
        "Combined anomalies (time + score issues) are flagged as high-priority concerns."
    )
    story.append(Paragraph(methodology_text, styles['Normal']))

    # Build PDF
    doc.build(story)
    logger.info(f"PDF report generated: {filepath}")
    return filepath
