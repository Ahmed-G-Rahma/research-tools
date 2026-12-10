import pandas as pd
import glob
import os
import re

# Set the directory containing the CSV files
folder_path = r"path\to\your\CSV_folder"  # Change this to your folder path

# Find all CSV files matching the pattern
csv_files = sorted(glob.glob(os.path.join(folder_path, "temperature_M_image_*.csv")))

# Check if files exist
if not csv_files:
    print("❌ No CSV files found in the directory!")
    exit()

# Step 1: Collect all unique Y_Direction values and store time-mapped DataFrames
y_values_set = set()
time_mapping = {}  # Dictionary to map filenames to time values
data_frames = []  # List to store individual DataFrames

for file in csv_files:
    # Extract time value from filename
    match = re.search(r"temperature_M_image_([\d\.e\+\-]+)", os.path.basename(file))
    if match:
        time_str = match.group(1).strip().rstrip('.')  # Remove trailing period if exists
        try:
            time_value = float(time_str)  # Convert cleaned time string to float
            time_mapping[file] = time_value
        except ValueError:
            print(f"❌ Skipped file due to invalid time format: {file}")
            continue
    else:
        print(f"❌ Skipping file (wrong format): {file}")
        continue

    # Read CSV file, handling empty files gracefully
    try:
        df = pd.read_csv(file, header=None, dtype=str)  # Read as strings first
    except pd.errors.EmptyDataError:
        print(f"❌ Skipped empty file: {file}")
        continue

    # Check if the file contains exactly two columns
    if df.shape[1] != 2:
        print(f"❌ Skipped file (incorrect column count): {file}")
        continue

    # Remove non-numeric values from Y_Direction column
    df = df[df[0].apply(lambda x: x.replace(".", "", 1).replace("-", "", 1).isdigit())]

    # Convert Y_Direction column to float
    df[0] = df[0].astype(float)

    # Rename columns (time as column header)
    df.columns = ["Y_Direction", f"{time_value:.6f}"]

    # Store DataFrame in list
    data_frames.append(df)

    # Collect Y_Direction values
    y_values_set.update(df["Y_Direction"].tolist())

# Ensure Y_Direction values are sorted numerically
expected_y_values = sorted(y_values_set)

# Step 2: Merge all DataFrames on Y_Direction
final_df = pd.DataFrame({"Y_Direction": expected_y_values})  # Start with just the Y_Direction column

for df in data_frames:
    final_df = final_df.merge(df, on="Y_Direction", how="outer")  # Merge using outer join

# Step 3: Sort final DataFrame by Y_Direction
final_df = final_df.sort_values(by="Y_Direction").reset_index(drop=True)

# Step 4: Sort columns numerically (Ensuring Time Columns Are Ordered)
column_order = ["Y_Direction"] + sorted(
    [col for col in final_df.columns if col != "Y_Direction"],
    key=lambda x: float(x)
)
final_df = final_df[column_order]

# Step 5: Save the normal merged file
output_file = os.path.join(folder_path, "merged_output_temperature_M_image_.csv")

try:
    if os.path.exists(output_file):
        os.remove(output_file)
    final_df.to_csv(output_file, index=False)
    print(f"✅ Merged file saved as: {output_file}")
except PermissionError:
    print(f"❌ Permission denied while deleting {output_file}. Close any open instances of the file.")

# Step 6: Save the transposed version
transposed_output_file = os.path.join(folder_path, "merged_output_transposed_temperature_M_image_.csv")

try:
    if os.path.exists(transposed_output_file):
        os.remove(transposed_output_file)
    final_df_transposed = final_df.set_index("Y_Direction").transpose()
    final_df_transposed.to_csv(transposed_output_file)
    print(f"✅ Transposed file saved as: {transposed_output_file}")
except PermissionError:
    print(f"❌ Permission denied while deleting {transposed_output_file}. Close any open instances of the file.")
