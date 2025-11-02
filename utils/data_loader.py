
import pandas as pd
import numpy as np
from typing import Tuple, List
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Required columns for the dataset - support both old and new formats
REQUIRED_COLUMNS_OLD = {
    'student_id', 'student_name', 'task_id', 'task_name',
    'completion_date', 'completion_time_hours', 'completion_percentage'
}

REQUIRED_COLUMNS_NEW = {
    'Student', 'module', 'section', 'task',
    'task completion date', 'Time_Format(Seconds )'
}


def load_data(file_input) -> pd.DataFrame:
    """
    Load course progress data from CSV or XLSX file.
    Args:
        file_input: Path to the data file (.csv or .xlsx) or file-like object from upload
    Returns:
        pd.DataFrame: Loaded data with standardized columns
    Raises:
        ValueError: If file format not supported, file empty, or required columns missing
    Example:
        df = load_data('course_progress.csv')
        # or
        df = load_data(uploaded_file)
    """
    try:
        # Determine if input is a file path (string) or file object
        if isinstance(file_input, str):
            # File path
            file_path = file_input
            file_name = file_path
            # Determine file type and read accordingly
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.xlsx'):
                try:
                    df = pd.read_excel(file_path, engine='openpyxl')
                except Exception:
                    # Try reading as TSV (tab-separated values)
                    df = pd.read_csv(file_path, sep='\t')
            else:
                raise ValueError("File format not supported. Please upload .csv or .xlsx")
        else:
            # File object (from Streamlit upload)
            file_obj = file_input
            file_name = file_obj.name
            # Determine file type from name and read accordingly
            if file_name.endswith('.csv'):
                df = pd.read_csv(file_obj)
            elif file_name.endswith('.xlsx'):
                try:
                    df = pd.read_excel(file_obj, engine='openpyxl')
                except Exception:
                    # Try reading as TSV (tab-separated values)
                    df = pd.read_csv(file_obj, sep='\t')
            else:
                raise ValueError("File format not supported. Please upload .csv or .xlsx")

        # Check if file is empty
        if df.empty:
            raise ValueError("File is empty or could not be read")

        # Standardize column names and format
        df = standardize_columns(df)

        logger.info(f"Successfully loaded {len(df)} rows from {file_name}")
        return df

    except pd.errors.ParserError:
        raise ValueError("File is empty or could not be read")
    except Exception as e:
        raise ValueError(f"Error loading file: {str(e)}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names and data format to match expected schema.

    Args:
        df: Raw DataFrame from file

    Returns:
        pd.DataFrame: DataFrame with standardized columns
    """
    df = df.copy()

    # Check which format we're dealing with
    columns = set(df.columns)

    if REQUIRED_COLUMNS_NEW.issubset(columns):
        # New format: Student, module, section, task, task completion date, Time_Format(Seconds )
        df = df.rename(columns={
            'Student': 'student_name',
            'module': 'module_name',
            'section': 'section_name',
            'task': 'task_name',
            'task completion date': 'completion_date',
            'Time_Format(Seconds )': 'completion_time_string'
        })

        # Create standardized IDs
        df['student_id'] = df['student_name'].str.extract(r'Student (\d+)').astype(int)
        df['task_id'] = df['task_name']  # Keep original task names as IDs

        # Parse time string to hours
        df['completion_time_hours'] = df['completion_time_string'].apply(parse_time_string)

        # Add completion percentage (assume 100% for completed tasks)
        df['completion_percentage'] = 100.0

        # Keep only required columns
        required_cols = ['student_id', 'student_name', 'task_id', 'task_name',
                        'completion_date', 'completion_time_hours', 'completion_percentage']
        df = df[required_cols]

    elif REQUIRED_COLUMNS_OLD.issubset(columns):
        # Old format already standardized
        pass
    else:
        missing_old = REQUIRED_COLUMNS_OLD - columns
        missing_new = REQUIRED_COLUMNS_NEW - columns
        error_msg = "File must contain either:\n"
        error_msg += f"Old format columns: {sorted(REQUIRED_COLUMNS_OLD)}\n"
        error_msg += f"New format columns: {sorted(REQUIRED_COLUMNS_NEW)}\n"
        if missing_old:
            error_msg += f"Missing old format columns: {sorted(missing_old)}\n"
        if missing_new:
            error_msg += f"Missing new format columns: {sorted(missing_new)}"
        raise ValueError(error_msg)

    return df


def parse_time_string(time_str: str) -> float:
    """
    Parse time string like '1 day 18 hours 17 mins 17 secs' to hours.

    Args:
        time_str: Time string to parse

    Returns:
        float: Time in hours (minimum 0.001 for valid entries)
    """
    if pd.isna(time_str) or time_str == '':
        return 0.001  # Small positive value instead of 0

    time_str = str(time_str).strip().lower()

    # Handle simple cases
    if 'sec' in time_str and 'day' not in time_str and 'hour' not in time_str and 'min' not in time_str:
        # Just seconds - handle formats like "5 secs", "0 secs"
        try:
            secs = float(time_str.replace('secs', '').replace('sec', '').strip())
            return max(secs / 3600, 0.001)  # Minimum 0.001 hours
        except:
            return 0.001

    # Parse complex time strings
    total_seconds = 0

    # Split by spaces and process each part
    parts = time_str.split()
    i = 0
    while i < len(parts):
        try:
            value = float(parts[i])
            unit = parts[i + 1] if i + 1 < len(parts) else ''

            if 'day' in unit:
                total_seconds += value * 24 * 3600
            elif 'hour' in unit:
                total_seconds += value * 3600
            elif 'min' in unit:
                total_seconds += value * 60
            elif 'sec' in unit:
                total_seconds += value

            i += 2
        except (ValueError, IndexError):
            i += 1

    # Ensure minimum positive value for valid time entries
    hours = total_seconds / 3600
    return max(hours, 0.001) if hours > 0 else 0.001


def validate_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validate and clean the data, removing invalid rows.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (cleaned_df, warnings_list)
        - cleaned_df: DataFrame with rows containing missing required columns removed
        - warnings_list: List of validation warnings

    Example:
        df_clean, warnings = validate_data(df)
    """
    warnings = []
    original_rows = len(df)

    # Make a copy to avoid modifying original
    df = df.copy()

    # Check for missing values in required columns
    required_cols = ['student_id', 'student_name', 'task_id', 'task_name',
                    'completion_date', 'completion_time_hours', 'completion_percentage']
    missing_in_required = df[required_cols].isnull().sum()
    if missing_in_required.any():
        missing_counts = missing_in_required[missing_in_required > 0]
        warnings.append(f"Found {missing_in_required.sum()} missing values in required columns")
        # Remove rows with missing required values
        df = df.dropna(subset=list(REQUIRED_COLUMNS))

    # Convert completion_date to datetime
    try:
        df['completion_date'] = pd.to_datetime(df['completion_date'], format='%d-%m-%Y %H:%M:%S')
    except Exception as e:
        try:
            # Fallback to automatic parsing
            df['completion_date'] = pd.to_datetime(df['completion_date'])
        except Exception as e2:
            warnings.append(f"Error parsing completion_date: {str(e)}, {str(e2)}")
            df = df.dropna(subset=['completion_date'])

    # Convert numeric columns
    try:
        df['completion_time_hours'] = pd.to_numeric(df['completion_time_hours'], errors='coerce')
        df['completion_percentage'] = pd.to_numeric(df['completion_percentage'], errors='coerce')
    except Exception as e:
        warnings.append(f"Error converting numeric columns: {str(e)}")

    # Validate numeric ranges
    invalid_time_rows = df[df['completion_time_hours'] <= 0].shape[0]
    if invalid_time_rows > 0:
        warnings.append(f"Found {invalid_time_rows} rows with invalid completion_time_hours (<= 0)")
        df = df[df['completion_time_hours'] > 0]

    invalid_percentage_rows = df[(df['completion_percentage'] < 0) | (df['completion_percentage'] > 100)].shape[0]
    if invalid_percentage_rows > 0:
        warnings.append(f"Found {invalid_percentage_rows} rows with invalid completion_percentage (not 0-100)")
        df = df[(df['completion_percentage'] >= 0) & (df['completion_percentage'] <= 100)]

    # Remove any remaining NaN values in numeric columns
    df = df.dropna(subset=['completion_time_hours', 'completion_percentage'])

    rows_removed = original_rows - len(df)
    if rows_removed > 0:
        warnings.append(f"Removed {rows_removed} rows due to validation errors")

    logger.info(f"Validation complete: {len(df)} rows retained from {original_rows}")

    return df, warnings


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess data by sorting, calculating metrics, and adding derived columns.

    Args:
        df: Validated DataFrame

    Returns:
        pd.DataFrame: Preprocessed DataFrame with additional columns

    Adds columns:
        - days_between_tasks: Days since previous task for same student
        - time_between_submissions: Hours between previous task for same student
        - task_sequence: Chronological task order (1, 2, 3...) per student

    Example:
        df_processed = preprocess_data(df_clean)
    """
    df = df.copy()

    # Ensure datetime format
    df['completion_date'] = pd.to_datetime(df['completion_date'])

    # Sort by student, then by completion date
    df = df.sort_values(['student_id', 'completion_date']).reset_index(drop=True)

    # Calculate days between tasks for same student
    df['days_between_tasks'] = df.groupby('student_id')['completion_date'].diff().dt.days
    df['days_between_tasks'] = df['days_between_tasks'].fillna(0)

    # Calculate time between submissions in hours (from previous completion date)
    df['time_between_submissions'] = df.groupby('student_id')['completion_date'].diff().dt.total_seconds() / 3600
    df['time_between_submissions'] = df['time_between_submissions'].fillna(0)

    # Calculate task sequence (chronological order) per student
    df['task_sequence'] = df.groupby('student_id').cumcount() + 1

    logger.info(f"Preprocessed data: added derived columns")

    return df
