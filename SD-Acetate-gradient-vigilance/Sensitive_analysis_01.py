from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

# Input directories (read-only)
FMRIPREP_DIR = Path('/home/clancy/ssd/SleepDisfunction/fmriprep')
XCPD_DIR = Path('/home/clancy/ssd/SleepDisfunction/xcpd_rest_gsr_03fd')
# Output relative to the working directory, NOT to the input directories
OUT_DIR = Path('Sensitive_analysis')
RUN_MAP = {'01': 'RW', '02': 'SD'}
SUBJECTS = [f'sub-{i:03d}' for i in range(1, 31)]
FD_THRESHOLD = 0.3
MIN_DURATION = 240.0


def exactly_one(paths, label):
    paths = sorted(paths)
    if len(paths) != 1:
        raise RuntimeError(f'{label}: expected 1 file, found {len(paths)}: {paths}')
    return paths[0]


def read_fd(path):
    return pd.to_numeric(pd.read_csv(path, sep='\t')['framewise_displacement'],
                         errors='raise').to_numpy(dtype=float)


def extract_scan(subject, run, fmriprep_dir, xcpd_dir):
    prefix = f'{subject}_task-rest_run-{run}'
    fdir = fmriprep_dir / subject / 'func'
    xdir = xcpd_dir / subject / 'func'
    confounds = exactly_one(fdir.glob(f'{prefix}_desc-confounds_timeseries.tsv'), prefix+' confounds')
    motion = exactly_one(xdir.glob(f'{prefix}_motion.tsv'), prefix+' motion')
    outliers = exactly_one(xdir.glob(f'{prefix}_outliers.tsv'), prefix+' outliers')
    sidecar = exactly_one(xdir.glob(f'{prefix}_space-*_desc-denoised_bold.json'), prefix+' BOLD JSON')
    with sidecar.open() as f:
        tr = float(json.load(f)['RepetitionTime'])
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError(f'{prefix}: invalid TR {tr}')

    fd_fmriprep = read_fd(confounds)
    fd = read_fd(motion)
    mask_df = pd.read_csv(outliers, sep='\t')
    mask_col = 'denoising' if 'denoising' in mask_df.columns else 'framewise_displacement'
    mask = pd.to_numeric(mask_df[mask_col], errors='raise').to_numpy(dtype=float)
    if len(fd) != len(mask) or not len(fd):
        raise ValueError(f'{prefix}: motion and outliers lengths differ or are empty')
    if not np.isin(mask, [0, 1]).all():
        raise ValueError(f'{prefix}: outlier mask is not binary')
    if np.isinf(fd).any() or (fd[np.isfinite(fd)] < 0).any():
        raise ValueError(f'{prefix}: invalid XCP-D FD values')
    if not np.isfinite(fd).any():
        raise ValueError(f'{prefix}: all FD values missing')
    if np.isnan(fd[1:]).any():
        raise ValueError(f'{prefix}: missing FD beyond first frame')
    mask = mask.astype(bool)
    total = len(mask)
    censored = int(mask.sum())
    retained = total - censored
    if retained == 0 or not np.isfinite(fd[~mask]).any():
        raise ValueError(f'{prefix}: no usable FD values after censoring')

    # Cross-check the fMRIPrep and XCP-D time axes. Do not remove dummy
    # scans a second time. Only compare FD values at mutually finite frames.
    n_removed = len(fd_fmriprep) - total
    if n_removed < 0:
        raise ValueError(f'{prefix}: XCP-D has more rows than fMRIPrep')
    fd_f_aligned = fd_fmriprep[n_removed:]
    valid = np.isfinite(fd_f_aligned) & np.isfinite(fd)
    fd_diff = fd[valid] - fd_f_aligned[valid]
    # Check threshold against the stored mask, never replace the stored mask.
    threshold_mismatches = int(np.sum((fd[valid] > FD_THRESHOLD) != mask[valid]))

    # Optional NIfTI header check (not required for the main extraction).
    # A full-length interpolated output can legitimately differ from the mask.
    bold_n = np.nan
    bold_status = 'not_checked'
    bold_file = sidecar.with_suffix('.nii.gz')
    if not bold_file.exists():
        bold_status = 'nifti_not_found'
    else:
        try:
            import nibabel as nib
        except ImportError:
            bold_status = 'nibabel_not_installed'
        else:
            shape = nib.load(str(bold_file)).shape
            if len(shape) != 4:
                bold_status = 'unexpected_dimension'
            else:
                bold_n = int(shape[3])
                if bold_n == retained and retained != total:
                    bold_status = 'matches_retained'
                elif bold_n == total:
                    bold_status = 'matches_total'
                else:
                    bold_status = 'length_mismatch'

    data = dict(subject=subject, run=run, condition=RUN_MAP[run],
                TR=tr, mean_FD=float(np.nanmean(fd)),
                mean_FD_post_censoring=float(np.nanmean(fd[~mask])),
                total_volumes=total, censored_n=censored, retained_n=retained,
                censored_proportion=censored/total,
                retained_proportion=retained/total,
                usable_duration=retained*tr)
    qc = dict(subject=subject, run=run, condition=RUN_MAP[run],
              fmriprep_rows=len(fd_fmriprep), xcpd_motion_rows=total,
              xcpd_outliers_rows=len(mask), row_difference=n_removed,
              xcpd_missing_fd=int(np.isnan(fd).sum()),
              fd_comparison_n=int(valid.sum()),
              fmriprep_mean_FD_matched=float(np.mean(fd_f_aligned[valid])) if valid.any() else np.nan,
              xcpd_mean_FD_matched=float(np.mean(fd[valid])) if valid.any() else np.nan,
              fd_max_abs_difference=float(np.max(np.abs(fd_diff))) if valid.any() else np.nan,
              threshold_mask_mismatches=threshold_mismatches,
              mask_column=mask_col, denoised_bold_volumes=bold_n,
              denoised_bold_length_check=bold_status,
              passes_min_duration=bool(retained*tr >= MIN_DURATION))
    return data, qc


def paired_summary(long):
    metrics = ['mean_FD', 'mean_FD_post_censoring', 'censored_n',
               'censored_proportion', 'retained_n', 'retained_proportion',
               'usable_duration']
    rows = []
    for metric in metrics:
        wide = long.pivot(index='subject', columns='condition', values=metric)
        rw, sd = wide['RW'].to_numpy(), wide['SD'].to_numpy()
        delta = sd - rw
        n = len(delta)
        se = np.std(delta, ddof=1) / np.sqrt(n)
        estimate = np.mean(delta)
        if se == 0:
            t, p = (np.nan, np.nan) if estimate == 0 else (np.sign(estimate)*np.inf, 0.0)
        else:
            t, p = stats.ttest_rel(sd, rw)
        half = stats.t.ppf(.975, n-1)*se
        rows.append(dict(metric=metric, N=n, RW_mean=np.mean(rw),
                         RW_SD=np.std(rw, ddof=1), SD_mean=np.mean(sd),
                         SD_SD=np.std(sd, ddof=1), estimate_SD_minus_RW=estimate,
                         SE=se, t=t, df=n-1, P=p,
                         CI_lower=estimate-half, CI_upper=estimate+half))
    return pd.DataFrame(rows)


def main(fmriprep_dir=FMRIPREP_DIR, xcpd_dir=XCPD_DIR, out_dir=OUT_DIR):
    for path in [fmriprep_dir, xcpd_dir]:
        if not path.is_dir():
            raise FileNotFoundError(path)
    data, qc = [], []
    for subject in SUBJECTS:
        for run in RUN_MAP:
            d, q = extract_scan(subject, run, fmriprep_dir, xcpd_dir)
            data.append(d)
            qc.append(q)
    long = pd.DataFrame(data)
    qc = pd.DataFrame(qc)
    assert len(long) == 60 and long.groupby('subject')['condition'].nunique().eq(2).all()
    assert (long['censored_n'] + long['retained_n'] == long['total_volumes']).all()
    wide = long.pivot(index='subject', columns='condition',
                      values=[c for c in long.columns if c not in ['subject', 'run', 'condition']])
    wide.columns = [f'{metric}_{condition}' for metric, condition in wide.columns]
    wide = wide.reset_index()
    wide['delta_FD'] = wide['mean_FD_SD'] - wide['mean_FD_RW']
    wide['delta_duration'] = wide['usable_duration_SD'] - wide['usable_duration_RW']
    group = paired_summary(long)
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir/'motion_duration_subject.csv', index=False)
    wide.to_csv(out_dir/'motion_duration_wide.csv', index=False)
    group.to_csv(out_dir/'motion_duration_group.csv', index=False)
    qc.to_csv(out_dir/'motion_duration_qc.csv', index=False)
    print('\n--- Data structure ---')
    print(long.groupby('condition').agg(N=('subject','size'), TR=('TR','unique'),
                                        total_volumes=('total_volumes','unique')).to_string())
    print('\n--- Paired comparisons: SD minus RW ---')
    print(group.to_string(index=False, float_format=lambda x: f'{x:.6g}'))
    print('\n--- QC ---')
    print('fMRIPrep minus XCP-D rows:', qc['row_difference'].value_counts().to_dict())
    print('Threshold-mask mismatches:', int(qc['threshold_mask_mismatches'].sum()))
    print('Scans below minimum duration:', int((~qc['passes_min_duration']).sum()))
    print('Minimum usable duration (s):', long['usable_duration'].min())
    print('BOLD length check:', qc['denoised_bold_length_check'].value_counts().to_dict())
    print('Output directory:', out_dir.resolve())
    if (~qc['passes_min_duration']).any():
        print('WARNING: some scans fail the 240-s criterion; inspect before further analysis.')
    if qc['threshold_mask_mismatches'].any():
        print('WARNING: stored mask differs from threshold in some frames; inspect QC.')
    if qc['denoised_bold_length_check'].eq('length_mismatch').any():
        print('WARNING: unexpected denoised BOLD lengths; inspect QC.')


if __name__ == '__main__':
    main()
