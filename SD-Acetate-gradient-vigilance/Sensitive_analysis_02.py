from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from nilearn import regions
from brainspace.gradient import GradientMaps

data_dir = Path("/home/clancy/ssd/SleepDisfunction/xcpd_24wmcfs03")
atlas = "/home/clancy/TemplateFlow/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-400Parcels7Networks_dseg.nii.gz"
network_file = "tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-400Parcels7Networks_dseg.tsv"
out_dir = Path("Sensitive_analysis")
n_components = 6


def compute_fc(item):
    subject, run = item
    func_file = data_dir / subject / "func" / (
        f"{subject}_task-rest_run-{run}_space-MNI152NLin2009cAsym_res-2_desc-denoisedSmoothed_bold.nii.gz"
    )
    signals = regions.img_to_signals_labels(
        str(func_file), labels_img=atlas, background_label=0, strategy="mean"
    )[0]
    fc = pd.DataFrame(signals).corr(method="pearson")
    fc = np.arctanh(fc.replace(1, 0).fillna(0).to_numpy())
    np.fill_diagonal(fc, 0)
    return {"subject": subject, "time": "Before" if run == "01" else "After", "fc": fc}


def get_network(label):
    networks = {
        "Vis": "Visual",
        "SomMot": "Somatomotor",
        "DorsAttn": "Dorsal Attention",
        "SalVentAttn": "Ventral Attention",
        "Limbic": "Limbic",
        "Cont": "Frontoparietal",
        "Default": "Default"
    }
    return next(value for key, value in networks.items() if key in label)


if __name__ == "__main__":
    out_dir.mkdir(exist_ok=True)
    subjects = sorted(pd.read_csv("gradient_df.csv", usecols=["subject"])["subject"].unique())
    items = [(subject, run) for subject in subjects for run in ("01", "02")]

    # FC matrices
    with ProcessPoolExecutor(max_workers=15) as executor:
        records = list(executor.map(compute_fc, items))

    # 26P RW reference
    reference_fc = np.mean([x["fc"] for x in records if x["time"] == "Before"], axis=0)
    np.fill_diagonal(reference_fc, 0)
    reference_model = GradientMaps(
        n_components=n_components, approach="dm", kernel="normalized_angle", random_state=1234
    )
    reference_model.fit(reference_fc, sparsity=0.9)
    reference_gradients = reference_model.gradients_
    gradient_names = [f"G{i + 1}" for i in range(n_components)]
    pd.DataFrame(reference_gradients, columns=gradient_names).to_csv(
        out_dir / "Sensitive_analysis_02_reference_gradients.csv", index=False
    )

    # Individual gradients
    gradient_tables = []
    for item in records:
        model = GradientMaps(
            n_components=n_components, approach="dm", kernel="normalized_angle",
            alignment="procrustes", random_state=1234
        )
        model.fit(item["fc"], sparsity=0.9, reference=reference_gradients)
        table = pd.DataFrame(model.aligned_, columns=gradient_names)
        table.insert(0, "roi", np.arange(1, 401))
        table.insert(0, "time", item["time"])
        table.insert(0, "subject", item["subject"])
        gradient_tables.append(table)

    # Network labels
    network_info = pd.read_csv(network_file, sep="\t")
    network_info["network"] = network_info["name"].map(get_network)
    gradient_df = pd.concat(gradient_tables, ignore_index=True)
    gradient_df = gradient_df.merge(network_info, left_on="roi", right_on="index", how="left")
    gradient_df.to_csv(out_dir / "Sensitive_analysis_02_gradient_df.csv", index=False)
