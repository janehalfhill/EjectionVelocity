from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. SETTINGS — change these to match your files
# --------------------------------------------------

CINES_DIR = Path("../../cines")

# CSV file containing the particle speed measurements
RESULTS_FILENAME = "summary.csv"

# Name of the column containing particle speeds
SPEED_COLUMN = "speed_m_per_s"

# Use only the first 10 particle measurements
N_PARTICLES = 10

# --------------------------------------------------
# 2. EXTRACT TEMPERATURE AND PRESSURE FROM FOLDER
# --------------------------------------------------

def extract_conditions(folder_name):
    """
    Examples:
        smallSMG_L9_12_4.8MPa-350C_velocity
        smallSMG_L9_2a_2.9MPa-304.5C_velocity
        smallSMG_L9_14_3MPa-201.7C_velocity
    """

    # Extract pressure in MPa
    mpa_match = re.search(
        r"(\d+(?:\.\d+)?)\s*MPa",
        folder_name,
        flags=re.IGNORECASE
    )

    # Extract temperature in Celsius
    c_match = re.search(
        r"-(\d+(?:\.\d+)?)\s*C(?:\b|_)",
        folder_name,
        flags=re.IGNORECASE
    )

    if not mpa_match or not c_match:
        return None, None

    pressure = float(mpa_match.group(1))
    temperature = float(c_match.group(1))

    return temperature, pressure

# --------------------------------------------------
# 3. READ EACH EXPERIMENT
# --------------------------------------------------

records = []

for experiment_dir in sorted(CINES_DIR.iterdir()):

    if not experiment_dir.is_dir():
        continue

    # Find the result file for this experiment
    result_file = experiment_dir / RESULTS_FILENAME

    if not result_file.exists():
        print(f"Missing results file: {experiment_dir.name}")
        continue

    # Read particle measurements
    df = pd.read_csv(result_file)

    # Check that required columns exist
    required_columns = [SPEED_COLUMN, "first_frame"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print(
            f"Missing columns {missing_columns} "
            f"in {result_file}"
        )
        continue

    # Convert frame and speed columns to numeric values
    df["first_frame"] = pd.to_numeric(
        df["first_frame"], errors="coerce"
    )

    df[SPEED_COLUMN] = pd.to_numeric(
        df[SPEED_COLUMN], errors="coerce"
    )

    # Exclude rows without a valid frame or speed
    df = df.dropna(
        subset=["first_frame", SPEED_COLUMN]
    )

    # Sort particles by their first appearance in the video
    df = df.sort_values(
        by="first_frame",
        ascending=True,
        kind="stable"
    )

    # Select the first 10 particles to appear
    first_particles = df.head(N_PARTICLES)

    if first_particles.empty:
        print(f"No valid particle measurements in {result_file}")
        continue

    # Calculate mean speed of those particles
    speeds = first_particles[SPEED_COLUMN]
    average_speed = speeds.mean()

    print(
        f"{experiment_dir.name}: "
        f"{len(first_particles)} particles selected, "
        f"mean speed = {average_speed:.3f} m/s"
    )

    # Extract temperature and pressure
    temperature, pressure = extract_conditions(
        experiment_dir.name
    )

    if temperature is None or pressure is None:
        print(
            f"Could not extract temperature and pressure "
            f"from {experiment_dir.name}"
        )
        continue

    records.append({
        "experiment": experiment_dir.name,
        "temperature": temperature,
        "pressure": pressure,
        "average_speed": average_speed,
        "n_particles": len(first_particles),
    })


# --------------------------------------------------
# 4. CREATE A SUMMARY TABLE
# --------------------------------------------------

results = pd.DataFrame(records)

if results.empty:
    raise ValueError(
        "No experiments were loaded. Check your folder "
        "names, CSV filenames, and speed column."
    )

print(results.to_string(index=False))

results.to_csv(
    CINES_DIR / "experiment_summary.csv",
    index=False
)

# --------------------------------------------------
# 5. PLOT PRESSURE / EJECTION VELOCITY DIAGRAM
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

scatter = ax.scatter(
    results["average_speed"],  # X-axis
    results["pressure"],       # Y-axis
    c=results["temperature"],  # Color represents temperature
    cmap="plasma",
    s=150,
    edgecolors="black",
    linewidths=0.8,
)

# Color scale for temperature
cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label("Temperature (°C)", fontsize=12)

# Axis labels
ax.set_xlabel("Average ejection velocity (m/s)", fontsize=12)
ax.set_ylabel("Pressure (MPa)", fontsize=12)

ax.set_title(
    "Ejection Velocity vs Pressure",
    fontsize=14
)

# Improve readability
ax.grid(True, linestyle="--", alpha=0.3)
ax.tick_params(axis="both", labelsize=10)

fig.tight_layout()

# Save the figure
fig.savefig(
    CINES_DIR / "pressure_velocity_temperature.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
