
import pandas as pd


def get_data_summary(df):
    """Generate a summary of dataset quality."""

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def clean_orders_data(df):
    """
    Clean the Olist orders dataset.
    Original data is never modified.
    """

    cleaned_df = df.copy()

    before = get_data_summary(cleaned_df)

    cleaning_log = []

    # 1. Remove exact duplicate rows
    duplicates = int(cleaned_df.duplicated().sum())

    if duplicates > 0:
        cleaned_df = cleaned_df.drop_duplicates()
        cleaning_log.append(
            f"Removed {duplicates} exact duplicate rows."
        )
    else:
        cleaning_log.append("No exact duplicate rows found.")

    # 2. Standardise text columns
    text_columns = cleaned_df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        cleaned_df[column] = cleaned_df[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    cleaning_log.append(
        "Removed unnecessary spaces from text values."
    )

    # 3. Convert date columns safely
    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in date_columns:
        if column in cleaned_df.columns:
            cleaned_df[column] = pd.to_datetime(
                cleaned_df[column],
                errors="coerce"
            )

    cleaning_log.append(
        "Converted available order date columns to datetime format."
    )

    # 4. Check order ID consistency
    if "order_id" in cleaned_df.columns:
        invalid_ids = (
            cleaned_df["order_id"].isna()
            | cleaned_df["order_id"].astype(str).str.strip().eq("")
        )

        invalid_count = int(invalid_ids.sum())

        cleaning_log.append(
            f"Found {invalid_count} records with missing or empty order IDs."
        )

    after = get_data_summary(cleaned_df)

    report = {
        "before": before,
        "after": after,
        "cleaning_log": cleaning_log,
        "rows_removed": before["rows"] - after["rows"],
    }

    return cleaned_df, report
