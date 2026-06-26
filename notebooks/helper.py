import pandas as pd

def rename_columns(
    df, 
    rename_dict=None, 
    inplace=True, 
    drop_others=False
):
    """
    Rename columns in a DataFrame with optional column filtering.

    Parameters:
    ----------
    df : pandas.DataFrame
        The input DataFrame.

    rename_dict : dict, optional
        Dictionary mapping old column names to new column names.
        Example: {"old_name": "new_name"}

    inplace : bool, default False
        If True, modifies the original DataFrame.
        If False, returns a new modified DataFrame.

    drop_others : bool, default False
        If True, drops columns not included in rename_dict
        (after renaming).

    Returns:
    -------
    pandas.DataFrame or None
        Returns modified DataFrame if inplace=False.
        Returns None if inplace=True.
    """

    if rename_dict is None or not rename_dict:
        print("Warning: No columns to rename. Provide a rename_dict.")
        return df if not inplace else None
    
    missing_cols = [col for col in rename_dict.keys() if col not in df.columns]
    if missing_cols:
        print(f"Warning: Columns not found in dataframe: {missing_cols}")
    
    renamed_cols = [
        rename_dict[col] for col in rename_dict.keys()
        if col in df.columns
    ]

    if inplace:
        df.rename(columns=rename_dict, inplace=True)
        if drop_others:
            cols_to_keep = list(rename_dict.values())
            cols_to_drop = [col for col in df.columns if col not in cols_to_keep]
            df.drop(columns=cols_to_drop, inplace=True)
        return None
    else:
        df_renamed = df.rename(columns=rename_dict)
        if drop_others:
            df_renamed = df_renamed[renamed_cols]
        return df_renamed

def convert_unix_to_datetime(
    df,
    column,
    new_column=None,
    unit=None,
    inplace=True
):
    """
    Convert a Unix timestamp column to pandas datetime dtype.

    Parameters:
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    column : str
        Name of column containing Unix timestamps.

    new_column : str, optional
        If provided, creates a new datetime column.
        If None, overwrites the original column.

    unit : str, optional
        Time unit: 's' (seconds) or 'ms' (milliseconds).
        If None, automatically inferred.

    inplace : bool, default False
        If True, modifies original DataFrame.

    Returns:
    -------
    pandas.DataFrame or None
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    df_work = df if inplace else df.copy()

    numeric_values = pd.to_numeric(df_work[column], errors="coerce")

    # Auto-detect unit if not provided
    if unit is None:
        valid_values = numeric_values.dropna()
        if valid_values.empty:
            raise ValueError(
                f"Column '{column}' does not contain numeric unix timestamps to infer unit."
            )

        sample_value = valid_values.iloc[0]
        unit = "ms" if sample_value > 10**12 else "s"

    datetime_series = pd.to_datetime(
        numeric_values,
        unit=unit,
        errors="coerce"
    )

    if new_column:
        df_work[new_column] = datetime_series
    else:
        df_work[column] = datetime_series

    return None if inplace else df_work

def check_data_range(
    df, 
    date_column='date'
):
    """
    Check the date range and record count of a DataFrame.

    Parameters:
    ----------
    df : pandas.DataFrame
        Input DataFrame to analyze.

    date_column : str, default 'date'
        Name of the column containing datetime values.

    Returns:
    -------
    dict or None
        Returns a dictionary with:
            - 'start_date': earliest date in the column
            - 'end_date': latest date in the column
            - 'record_count': total number of rows
        Returns None if DataFrame is empty or column is missing.

    Notes:
    -----
    - Assumes the date_column is already in datetime format.
    - Prints summary information to console.
    """

    if df.empty:
        print("Error: DataFrame is empty")
        return None
    
    if date_column not in df.columns:
        print(f"Error: Column '{date_column}' not found in dataframe")
        return None    
  
    start_date = df[date_column].min()
    end_date = df[date_column].max()
    record_count = len(df)

    print(f"Dataset has data from {start_date} to {end_date}")
    print(f"Total records: {record_count}")
    
    return {
        'start_date': start_date,
        'end_date': end_date,
        'record_count': record_count
    }

def truncate_date_range(
    df, 
    start_date, 
    end_date, 
    date_column='date', 
    inplace=True
):
    """
    Truncate a DataFrame to a specified date range.

    Parameters:
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    start_date : str or datetime-like
        Start date (inclusive).

    end_date : str or datetime-like
        End date (exclusive).

    date_column : str, default 'date'
        Name of the column containing datetime values.

    inplace : bool, default False
        If True, modifies the original DataFrame.
        If False, returns a new truncated DataFrame.

    Returns:
    -------
    pandas.DataFrame or None
        Returns truncated DataFrame if inplace=False.
        Returns None if inplace=True.

    Notes:
    -----
    - Automatically converts date_column to datetime if necessary.
    - Date filtering is inclusive of start_date and end_date.
    """

    if df.empty:
        return df if not inplace else None
    
    if date_column not in df.columns:
        return df if not inplace else None
    
    # Convert date column to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        df[date_column] = pd.to_datetime(df[date_column])
    
    # Convert start_date and end_date to datetime
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    # Create mask for filtering
    mask = (df[date_column] >= start_dt) & (df[date_column] < end_dt)

    if inplace:
        df.drop(df[~mask].index, inplace=True)
        return None
    else:
        return df.loc[mask].copy()
    
def check_date_integrity(
    df,
    date_column='date',
    freq='D',
    return_missing=False
):
    """
    Check for duplicate and missing dates within a DataFrame.

    Parameters:
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    date_column : str, default 'date'
        Name of the column containing datetime values.

    freq : str, default 'D'
        Expected frequency of dates (e.g., 'D', 'W', 'MS').

    return_missing : bool, default False
        If True, returns the list of missing dates.

    Returns:
    -------
    dict
        Dictionary containing:
            - duplicates (int)
            - missing_count (int)
            - expected_periods (int)
            - actual_rows (int)
            - date_start (Timestamp)
            - date_end (Timestamp)

        If return_missing=True, also includes:
            - missing_dates (DatetimeIndex)
            - missing_dates_by_weekday (pd.Series) ← count of missing per weekday
            - missing_dates_detail (pd.DataFrame) ← date + day name

    Notes:
    -----
    - Automatically converts date_column to datetime if necessary.
    - Uses actual min/max dates in dataset to construct expected range.
    - Does not modify the original DataFrame.
    """

    import pandas as pd

    if df.empty:
        return {
            "duplicates": 0,
            "missing_count": 0,
            "expected_periods": 0,
            "actual_rows": 0,
            "date_start": None,
            "date_end": None
        }

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in DataFrame.")

    df_copy = df.copy()
    df_copy = df_copy.sort_values(date_column)

    # Ensure datetime
    df_copy[date_column] = pd.to_datetime(df_copy[date_column])

    # Duplicate count
    duplicate_count = df_copy[date_column].duplicated().sum()

    # Build expected date range
    date_start = df_copy[date_column].min()
    date_end   = df_copy[date_column].max()

    expected_range = pd.date_range(start=date_start, end=date_end, freq=freq)
    missing_dates  = expected_range.difference(df_copy[date_column])

    result = {
        "duplicates"       : int(duplicate_count),
        "missing_count"    : int(len(missing_dates)),
        "expected_periods" : int(len(expected_range)),
        "actual_rows"      : int(len(df_copy)),
        "date_start"       : date_start,
        "date_end"         : date_end
    }

    if return_missing:
        # Detailed dataframe with date + day name
        missing_detail = pd.DataFrame({
            "date"    : missing_dates,
            "weekday" : missing_dates.day_name()
        })

        # Summary count by weekday, ordered Mon→Sun
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekday_counts = (
            missing_detail['weekday']
            .value_counts()
            .reindex(weekday_order)
            .fillna(0)
            .astype(int)
        )

        result["missing_dates"]           = missing_dates
        result["missing_dates_detail"]    = missing_detail
        result["missing_dates_by_weekday"] = weekday_counts

    return result

def check_datetime_format(
    df,
    column="date",
    new_column=None,
    inplace=True
):
    """
    Ensure a column is datetime and contains date only (no time component).
    Automatically detects Unix timestamps and converts appropriately.

    Parameters:
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    column : str
        Name of column to convert.

    new_column : str, optional
        If provided, stores date-only values in a new column.
        If None, overwrites original column.

    inplace : bool, default False
        If True, modifies original DataFrame.

    Returns:
    -------
    pandas.DataFrame or None
    """

    import pandas as pd
    import numpy as np

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    df_work = df if inplace else df.copy()
    series = df_work[column]

    # ======================= CASE 1: Already datetime =======================
    if pd.api.types.is_datetime64_any_dtype(series):
        datetime_series = series

    # ======================= CASE 2: Possible Unix timestamp =================
    elif pd.api.types.is_numeric_dtype(series):

        sample_value = series.dropna().iloc[0]

        # Heuristic: large numbers likely Unix
        if sample_value > 10**12:        # milliseconds
            datetime_series = convert_unix_to_datetime(
                df_work, column, unit="ms", inplace=False
            )[column]
        elif sample_value > 10**9:       # seconds
            datetime_series = convert_unix_to_datetime(
                df_work, column, unit="s", inplace=False
            )[column]
        else:
            datetime_series = pd.to_datetime(series, errors="coerce")

    # ======================= CASE 3: String/object ==========================
    else:
        datetime_series = pd.to_datetime(series, errors="coerce")

    # ======================= Normalize (remove time) ========================
    date_only = datetime_series.dt.tz_localize(None) if datetime_series.dt.tz else datetime_series
    date_only = date_only.dt.normalize()

    if new_column:
        df_work[new_column] = date_only
    else:
        df_work[column] = date_only

    return None if inplace else df_work