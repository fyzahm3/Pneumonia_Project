import pandas as pd
import os

print("Starting dataset preparation...")

# --- 1. Load the Dataset ---
# Build a robust, absolute path to the file to avoid relative path issues
try:
    # Get the absolute path to the directory this script is in (e.g., .../Pneumonia_Project/notebooks)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    # Go up one level to get the project's root folder (e.g., .../Pneumonia_Project)
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

    # Join the root path with the 'data' folder and the filename
    input_csv_path = os.path.join(PROJECT_ROOT, 'data', 'Data_Entry_2017.csv')

    print(f"Trying to load file from absolute path: {input_csv_path}")

    df = pd.read_csv(input_csv_path)
    print(f"Successfully loaded {input_csv_path}. Found {len(df)} records.")

except FileNotFoundError:
    print(f"Error: {input_csv_path} not found.")
    print("Please ensure 'Data_Entry_2017.csv' is inside the 'data' folder.")
    raise
except NameError:
    print("\n--- ERROR ---")
    print("This script is designed to be run as a .py file from your terminal.")
    print("Please run it using: python3 notebooks/create_labels.py")
    print("---------------\n")
    raise

# --- 2. Define Severity Rules ---
# Base condition for pneumonia
PNEUMONIA_FINDINGS = ['Pneumonia', 'Infiltration']

# Co-morbidities that indicate higher severity
MAJOR_FINDINGS = ['Effusion', 'Atelectasis', 'Consolidation', 'Edema', 'Fibrosis']

# --- 3. Create the Labeling Function ---
def assign_severity_label(finding_labels):
    """
    Applies our custom severity logic to the label string for a single image.
    
    Returns:
    -1: Not a case of interest
     0: Normal (No Finding)
     1: Mild (Pneumonia/Infiltration only)
     2: Moderate (Pneumonia/Infiltration + 1 major finding)
     3: Severe (Pneumonia/Infiltration + 2 or more major findings)
    """
    
    # Check for Normal
    if 'No Finding' in finding_labels:
        return 0

    # Check for base pneumonia condition
    has_pneumonia = any(finding in finding_labels for finding in PNEUMONIA_FINDINGS)

    if not has_pneumonia:
        return -1 

    # If it IS pneumonia, count co-occurring major findings
    co_occurrence_count = 0
    for finding in MAJOR_FINDINGS:
        if finding in finding_labels:
            co_occurrence_count += 1
            
    # Apply severity rules
    if co_occurrence_count >= 2:
        return 3  # Severe
    elif co_occurrence_count == 1:
        return 2  # Moderate
    else:
        return 1  # Mild

# --- 4. Apply the Function to the Entire DataFrame ---
print("Applying severity rules to all images...")
df['severity_label'] = df['Finding Labels'].apply(assign_severity_label)

# --- 5. Filter for Relevant Cases ---
# We only want to keep the images we've labeled 0, 1, 2, or 3.
final_df = df[df['severity_label'] != -1].copy()

# --- 6. Report and Save the New Dataset ---
print("\n--- Labeling Complete ---")
print("Distribution of new severity labels:")
print(final_df['severity_label'].value_counts().sort_index())

# Create a mapping for clarity
label_map = {
    0: 'Normal',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe'
}
final_df['severity_name'] = final_df['severity_label'].map(label_map)

# Save only the columns we need for training
output_df = final_df[['Image Index', 'severity_label', 'severity_name']]

# --- THIS IS THE UPDATED LINE ---
# Use the robust PROJECT_ROOT path for saving the file
output_filename = os.path.join(PROJECT_ROOT, 'data', 'labeled_pneumonia_severity.csv') 

output_df.to_csv(output_filename, index=False)

print(f"\nSuccessfully saved new dataset to '{output_filename}'")
print(f"Total images for training: {len(output_df)}")