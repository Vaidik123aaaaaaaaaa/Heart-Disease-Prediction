
import streamlit as st
import pandas as pd
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Dataset Viewer",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction")
st.subheader("Dataset Loading, Manual Parsing, Sorting & Pagination")

st.write(
    "Upload your Heart Disease CSV file. "
    "This application manually detects the delimiter "
    "and parses the dataset."
)

# ==========================================
# 2. MANUAL CSV PARSER
# ========================================== 

def manual_parse(text, delimiter):

    rows = []
    row = []
    field = ""

    inside_quotes = False
    i = 0

    while i < len(text):

        char = text[i]

        # Handle quoted fields
        if char == '"':

            if inside_quotes:

                # Escaped double quote
                if (
                    i + 1 < len(text)
                    and text[i + 1] == '"'
                ):
                    field += '"'
                    i += 1

                else:
                    inside_quotes = False

            else:

                if field == "":
                    inside_quotes = True

                else:
                    field += char

        # Handle delimiter
        elif char == delimiter and not inside_quotes:

            row.append(field)
            field = ""

        # Handle new lines
        elif char == "\n" and not inside_quotes:

            row.append(field)

            if any(value.strip() for value in row):
                rows.append(row)

            row = []
            field = ""

        elif char == "\r" and not inside_quotes:

            # Ignore CR in CRLF; LF will end the row.
            if i + 1 < len(text) and text[i + 1] == "\n":
                pass

            else:
                row.append(field)

                if any(value.strip() for value in row):
                    rows.append(row)

                row = []
                field = ""

        else:

            field += char

        i += 1

    if inside_quotes:
        raise ValueError("CSV contains an unclosed quoted field.")

    # Add final row
    if field != "" or row:

        row.append(field)

        if any(value.strip() for value in row):
            rows.append(row)

    return rows


# ==========================================
# 3. AUTOMATIC DELIMITER DETECTION
# ==========================================

def detect_delimiter(text):

    delimiters = [",", ";", "\t", "|"]

    best_delimiter = ","
    best_score = -1

    for delimiter in delimiters:

        try:

            parsed_rows = manual_parse(
                text[:100000],
                delimiter
            )

            if len(parsed_rows) < 2:
                continue

            # Check consistency of column counts
            widths = [
                len(row) for row in parsed_rows[:30]
            ]

            most_common_width = max(
                set(widths),
                key=widths.count
            )

            consistency = (
                widths.count(most_common_width)
                / len(widths)
            )

            # Prefer delimiters that create multiple columns
            if most_common_width > 1:

                score = (
                    consistency * 100
                    + most_common_width
                )

                if score > best_score:

                    best_score = score
                    best_delimiter = delimiter

        except Exception:
            continue

    return best_delimiter


# ==========================================
# 4. MANUAL FILE LOADING
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Heart Disease CSV Dataset",
    type=["csv", "txt"]
)

if uploaded_file is not None:

    try:

        file_content = uploaded_file.getvalue()

        text = file_content.decode("utf-8-sig")

        st.success("File uploaded successfully!")

        # Detect delimiter
        delimiter = detect_delimiter(text)

        delimiter_name = {
            ",": "Comma (,)",
            ";": "Semicolon (;)",
            "\t": "Tab",
            "|": "Pipe (|)"
        }

        st.info(
            "Detected Delimiter: "
            + delimiter_name[delimiter]
        )

        # Parse file manually
        parsed_data = manual_parse(
            text,
            delimiter
        )

        if len(parsed_data) < 2:
            st.error("Dataset must contain a header and data rows.")
            st.stop()

        # First row contains column names
        headers = [
            header.strip()
            for header in parsed_data[0]
        ]

        # Remaining rows contain records
        records = parsed_data[1:]

        # Validate all rows have the same number of columns
        valid_records = []
        invalid_count = 0

        for record in records:

            if len(record) == len(headers):

                valid_records.append(record)

            else:

                invalid_count += 1

        if invalid_count > 0:

            st.warning(
                f"{invalid_count} malformed rows were skipped."
            )

        if not valid_records:
            st.error("No valid data rows found.")
            st.stop()

        # ==========================================
        # 5. CREATE DISPLAY DATAFRAME
        # ==========================================

        # Pandas is used only to display parsed data.
        # It is NOT used to load or parse the file.

        df = pd.DataFrame(
            valid_records,
            columns=headers
        )

        # ==========================================
        # 6. DATASET INFORMATION
        # ==========================================

        st.divider()

        st.header("📊 Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(df)
        )

        col2.metric(
            "Total Columns",
            len(headers)
        )

        col3.metric(
            "Invalid Rows",
            invalid_count
        )

        st.write("### Dataset Column Names")

        st.write(headers)

        # ==========================================
        # 7. SORTING OPTIONS
        # ==========================================

        st.divider()

        st.header("🔃 Dataset Sorting")

        sort_col, sort_order = st.columns(2)

        with sort_col:

            selected_column = st.selectbox(
                "Select Column",
                headers
            )

        with sort_order:

            order = st.selectbox(
                "Sorting Order",
                ["Ascending", "Descending"]
            )

        # Sorting manually using Python
        column_index = headers.index(selected_column)

        def sort_key(record):

            value = record[column_index].strip()

            try:

                number = float(value)

                return (0, number)

            except ValueError:

                return (1, value.lower())

        sorted_records = sorted(
            valid_records,
            key=sort_key,
            reverse=(order == "Descending")
        )

        st.success(
            f"Sorted by {selected_column} "
            f"({order})"
        )

        # ==========================================
        # 8. PAGINATION SETTINGS
        # ==========================================

        st.divider()

        st.header("📄 Dataset Pagination")

        page_size = st.selectbox(
            "Records Per Page",
            [5, 10, 20, 50, 100],
            index=1
        )

        total_records = len(sorted_records)

        total_pages = (
            total_records + page_size - 1
        ) // page_size

        if "current_page" not in st.session_state:
            st.session_state.current_page = 1

        # Keep current page valid after changing page size
        st.session_state.current_page = min(
            st.session_state.current_page,
            total_pages
        )

        nav1, nav2, nav3 = st.columns([1, 2, 1])

        with nav1:

            if st.button(
                "⬅ Previous",
                disabled=st.session_state.current_page <= 1
            ):

                st.session_state.current_page -= 1

                st.rerun()

        with nav2:

            selected_page = st.number_input(
                "Page Number",
                min_value=1,
                max_value=total_pages,
                value=st.session_state.current_page,
                step=1
            )

            if selected_page != st.session_state.current_page:

                st.session_state.current_page = int(
                    selected_page
                )

                st.rerun()

        with nav3:

            if st.button(
                "Next ➡",
                disabled=st.session_state.current_page >= total_pages
            ):

                st.session_state.current_page += 1

                st.rerun()

        # Calculate records for selected page
        start_index = (
            st.session_state.current_page - 1
        ) * page_size

        end_index = min(
            start_index + page_size,
            total_records
        )

        page_records = sorted_records[
            start_index:end_index
        ]

        # ==========================================
        # 9. DISPLAY DATASET
        # ==========================================

        st.subheader("Heart Disease Dataset")

        st.caption(
            f"Showing records {start_index + 1} "
            f"to {end_index} out of {total_records}"
        )

        page_df = pd.DataFrame(
            page_records,
            columns=headers
        )

        st.dataframe(
            page_df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            f"Page {st.session_state.current_page} "
            f"of {total_pages}"
        )

        # ==========================================
        # 10. DOWNLOAD PARSED DATASET
        # ==========================================

        st.divider()

        st.header("⬇ Download Dataset")

        csv_content = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Parsed Dataset",
            data=csv_content,
            file_name="parsed_heart_dataset.csv",
            mime="text/csv"
        )

        st.success(
            "Dataset loaded, parsed, sorted "
            "and displayed successfully!"
        )

    except UnicodeDecodeError:

        st.error(
            "Unable to decode this file as UTF-8. "
            "Please save your CSV file using UTF-8 encoding."
        )

    except Exception as error:

        st.error(f"Error: {error}")

else:

    st.warning(
        "Please upload your Heart Disease CSV file to continue."
    )

    st.info(
        "Supported formats: CSV and TXT"
    )

