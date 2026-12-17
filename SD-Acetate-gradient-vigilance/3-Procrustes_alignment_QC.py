import os
import re
from glob import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from brainspace.gradient import GradientMaps

# =========================================================
# Parameters
# =========================================================

matrix_dir = "NetFunc_Yeo400"
output_dir = "gradient_results"
n_components = 6

# =========================================================
# Load existing reference gradients
# =========================================================

reference_gradients = np.loadtxt(
    os.path.join(output_dir, "reference_gradients.csv"),
    delimiter=","
)

# =========================================================
# Compute individual gradients and alignment quality
# =========================================================

files = sorted(
    glob(os.path.join(matrix_dir, "PearCorZ_sub-*_*.txt"))
)

qc_rows = []

for file in files:

    basename = os.path.basename(file)

    match = re.search(
        r"PearCorZ_(sub-\d+)_(01|02)\.txt",
        basename
    )

    subject = match.group(1)
    run = match.group(2)
    condition = "RW" if run == "01" else "SD"

    # Read FC matrix
    fc = np.loadtxt(file)
    np.fill_diagonal(fc, 0)

    # Compute gradients and Procrustes alignment
    model = GradientMaps(
        n_components=n_components,
        approach="dm",
        kernel="normalized_angle",
        alignment="procrustes",
        random_state=1234
    )

    model.fit(
        fc,
        sparsity=0.9,
        reference=reference_gradients
    )

    unaligned_gradient = model.gradients_
    aligned_gradient = model.aligned_

    # Spatial correlation with reference gradients
    for i in range(n_components):

        rho_before = spearmanr(
            reference_gradients[:, i],
            unaligned_gradient[:, i]
        )[0]

        rho_after = spearmanr(
            reference_gradients[:, i],
            aligned_gradient[:, i]
        )[0]

        qc_rows.append({
            "subject": subject,
            "condition": condition,
            "gradient": f"G{i + 1}",
            "rho_before": rho_before,
            "rho_after": rho_after,
            "delta_rho": rho_after - rho_before,
            "abs_rho_before": abs(rho_before),
            "abs_rho_after": abs(rho_after),
            "delta_abs_rho": abs(rho_after) - abs(rho_before)
        })

    print(f"Completed: {subject}, {condition}")

# =========================================================
# Save results
# =========================================================

qc_df = pd.DataFrame(qc_rows)

qc_df.to_csv(
    os.path.join(output_dir, "procrustes_alignment_QC.csv"),
    index=False
)
