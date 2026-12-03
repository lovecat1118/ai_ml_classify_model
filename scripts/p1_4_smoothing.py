
import os
import numpy as np
from glob import glob

# -----------------------------------------
# 1. Path Settings
# -----------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_SIZE = 5

LEFT_FOOT = 31
RIGHT_FOOT = 32


# -----------------------------------------
# 2. Moving Average Smoothing
# -----------------------------------------

def moving_average(sequence, window_size=5):
    """
    sequence: (T, 33, 3)
    Apply moving average along the frame axis.
    """

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number.")

    pad = window_size // 2

    # Extend first and last frames to preserve sequence length
    padded = np.pad(
        sequence,
        ((pad, pad), (0, 0), (0, 0)),
        mode="edge"
    )

    smoothed = np.zeros_like(sequence, dtype=np.float64)

    for t in range(sequence.shape[0]):
        smoothed[t] = np.mean(
            padded[t:t + window_size],
            axis=0
        )

    return smoothed


# -----------------------------------------
# 3. Ground Alignment
# -----------------------------------------

def correct_ground_height(sequence):
    """
    Align the lowest foot joint to Y = 0 in each frame.
    """

    sequence = sequence.copy()

    foot_y = np.minimum(
        sequence[:, LEFT_FOOT, 1],
        sequence[:, RIGHT_FOOT, 1]
    )

    sequence[:, :, 1] -= foot_y[:, None]

    # Prevent joints from going below ground
    sequence[:, :, 1] = np.maximum(
        sequence[:, :, 1],
        0
    )

    return sequence


# -----------------------------------------
# 4. Process Files
# -----------------------------------------

def main():

    target_paths = sorted(
        glob(os.path.join(INPUT_DIR, "*_target.npy"))
    )

    print(f"Found {len(target_paths)} target files")

    for path in target_paths:

        base = os.path.basename(path).replace(
            "_target.npy", ""
        )

        print(f"\nProcessing: {base}")

        # Load height-corrected motion data
        target = np.load(path)

        print(f"Input shape: {target.shape}")

        # Apply moving average
        smoothed = moving_average(
            target,
            WINDOW_SIZE
        )

        # Re-align ground height
        smoothed = correct_ground_height(smoothed)

        # Save result
        output_path = os.path.join(
            OUTPUT_DIR,
            f"{base}_smoothed.npy"
        )

        np.save(output_path, smoothed)

        print(f"Saved: {output_path}")
        print(f"Output shape: {smoothed.shape}")

    print("\nSmoothing completed.")


if __name__ == "__main__":
    main()
