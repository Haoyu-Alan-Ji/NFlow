"""Patch only runner.py real-data MCMC discrepancies.

Boston/GSE: original features are unknown-truth candidates; appended
negative controls are KNOWN zero by construction (data.noise_start).
Does not modify models, datasets, schedules, MCMC, or synthetic metrics.
"""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
path = root / 'rebuttal27' / 'runner.py'
raw = path.read_bytes()
newline = '\r\n' if b'\r\n' in raw else '\n'
src = raw.decode('utf-8-sig').replace('\r\n', '\n')
if '# REAL_KNOWN_ZERO_V2' in src:
    print('Real-data known-zero metrics are already installed.')
    raise SystemExit(0)

old_import = 'from Python.metric import recovery_metrics'
new_import = 'from Python.metric import recovery_metrics, kde_skl_1d, kde_skl_2d, bernoulli_js'
if new_import not in src:
    if src.count(old_import) != 1:
        raise RuntimeError('Metrics import not recognized; no file changed.')
    src = src.replace(old_import, new_import, 1)

helper = '''\n# REAL_KNOWN_ZERO_V2: use injected negative controls as known zeros.\ndef real_known_zero_metrics(B, A, ref, beta_eps, seed, noise_start):
    """Descriptive VI-to-MCMC distances, partitioned by feature provenance.

    Original features are NOT known active; only appended noise features
    are known zero. Pairwise comparisons are selected from original-feature
    pairs by a fixed RNG seed, never by MCMC PIP.
    """
    b = np.asarray(B, dtype=float)
    a = np.asarray(A, dtype=float)
    rb = np.asarray(ref['beta'], dtype=float)
    rp = np.asarray(ref['pip'], dtype=float)
    p = b.shape[1]
    n = int(noise_start)
    if not (0 < n < p) or rb.shape[1] != p or a.shape[1] != p or rp.size != p:
        raise ValueError('Real-data feature provenance or MCMC dimensions mismatch')
    original = np.arange(n, dtype=int)
    known_zero = np.arange(n, p, dtype=int)
    pip = a.mean(0)

    marginal = []
    for j in original:
        try:
            marginal.append(kde_skl_1d(b[:, j], rb[:, j]))
        except (ValueError, np.linalg.LinAlgError):
            marginal.append(np.nan)
    all_pairs = [(int(original[i]), int(original[j]))
                 for i in range(n) for j in range(i + 1, n)]
    rng = np.random.default_rng(int(seed) + 7482)
    sampled = rng.choice(len(all_pairs), size=min(10, len(all_pairs)), replace=False)
    pairs = [all_pairs[i] for i in sorted(sampled)]
    pairwise = []
    for j, k in pairs:
        try:
            pairwise.append(kde_skl_2d(b[:, [j, k]], rb[:, [j, k]]))
        except (ValueError, np.linalg.LinAlgError):
            pairwise.append(np.nan)
    marginal = np.asarray(marginal, dtype=float)
    pairwise = np.asarray(pairwise, dtype=float)
    mv = marginal[np.isfinite(marginal)]
    pv = pairwise[np.isfinite(pairwise)]
    reference_on = np.abs(rb) > beta_eps
    joint = [abs(np.mean((a[:, j] > 0.5) & (a[:, k] > 0.5)) -
                 np.mean(reference_on[:, j] & reference_on[:, k])) for j, k in pairs]

    return {
        'original_feature_SKL': float(np.median(mv)) if len(mv) else np.nan,
        'known_zero_JS': float(np.median([bernoulli_js(pip[j], rp[j])
                                         for j in known_zero])),
        'original_pairwise_SKL': float(np.median(pv)) if len(pv) else np.nan,
        'original_SW2': active_joint_sw2(b, rb, original, seed),
        'PIP_RMSE_vs_MCMC': float(np.sqrt(np.mean((pip - rp)**2))),
        'beta_mean_RMSE_vs_MCMC': float(np.sqrt(np.mean((b.mean(0) - rb.mean(0))**2))),
        'joint_PIP_MAE_vs_MCMC': float(np.mean(joint)) if joint else np.nan,
        'n_original_features': n,
        'n_known_zero': int(p - n),
        'n_marginal_SKL_valid': int(len(mv)),
        'n_pairwise_SKL_valid': int(len(pv)),
    }
'''

# Replace any prior top-PIP-based real-data helper, or insert new helper.
a = src.find('\n# REAL_MCMC_GAP_V1')
if a >= 0:
    b = src.find('\ndef fit_one(', a)
    if b < 0:
        raise RuntimeError('Older real-data helper cannot be delimited safely.')
    src = src[:a] + '\n' + helper + src[b:]
else:
    b = src.find('\ndef fit_one(')
    if b < 0 or 'def active_joint_sw2(' not in src:
        raise RuntimeError('runner.py helper placement not recognized.')
    src = src[:b] + '\n' + helper + src[b:]

fit_start = src.find('def fit_one(')
fit_end = src.find('\ndef run_dataset(', fit_start)
if fit_start < 0 or fit_end < 0:
    raise RuntimeError('fit_one section not recognized.')
part = src[fit_start:fit_end]
old_call = 'row.update(real_mcmc_gap_metrics(B, ref, beta_eps, data.seed))'
new_call = 'row.update(real_known_zero_metrics(B, A, ref, beta_eps, data.seed, data.noise_start))'
if old_call in part:
    part = part.replace(old_call, new_call, 1)
else:
    anchor = "    print(f'[result]"
    if part.count(anchor) != 1:
        raise RuntimeError('Cannot locate fit_one result assembly.')
    addition = '''    if data.beta_true is None and ref is not None and data.noise_start is not None:
        row.update(real_known_zero_metrics(B, A, ref, beta_eps, data.seed, data.noise_start))
'''
    part = part.replace(anchor, addition + anchor, 1)
src = src[:fit_start] + part + src[fit_end:]

r_start = src.find('def run_dataset(')
r_end = src.find('\ndef save(', r_start)
if r_start < 0 or r_end < 0:
    raise RuntimeError('run_dataset section not recognized.')
part = src[r_start:r_end]
loc_after_methods = part.find('    for method,depth in methods:')
if loc_after_methods < 0:
    raise RuntimeError('Method loop not located; no file changed.')
# Insert the true-real-data output branch before any older real-data output.
first_real = part.find('    if data.beta_true is None:', loc_after_methods)
first_columns = part.find("    columns = ['dataset'", loc_after_methods)
if first_real >= 0:
    pos = first_real
elif first_columns >= 0:
    pos = first_columns
else:
    raise RuntimeError('Output column block not recognized; no file changed.')
real_branch = '''    if data.beta_true is None and data.noise_start is not None:
        cols = ['dataset','family','seed','method',
                'original_feature_SKL','known_zero_JS','original_pairwise_SKL','original_SW2',
                'PIP_RMSE_vs_MCMC','beta_mean_RMSE_vs_MCMC','joint_PIP_MAE_vs_MCMC',
                'noise_FPR','noise_PIP_mean','test_nll','test_mse',
                'test_classification_auroc','test_classification_auprc',
                'n_original_features','n_known_zero',
                'n_marginal_SKL_valid','n_pairwise_SKL_valid','wall_seconds']
        for row in rows:
            if row.get('method') == 'MCMC_original_R_ESS' and ref is not None:
                row.update(original_feature_SKL=0.,known_zero_JS=0.,
                           original_pairwise_SKL=0.,original_SW2=0.,
                           PIP_RMSE_vs_MCMC=0.,beta_mean_RMSE_vs_MCMC=0.,
                           joint_PIP_MAE_vs_MCMC=0.,
                           n_original_features=int(data.noise_start),
                           n_known_zero=int(data.X.shape[1]-data.noise_start))
        return pd.DataFrame(rows).reindex(columns=cols)
'''
part = part[:pos] + real_branch + part[pos:]
src = src[:r_start] + part + src[r_end:]

compile(src, str(path), 'exec')
backup = path.with_name('runner.py.before_known_zero_metrics')
if backup.exists():
    raise RuntimeError(f'Backup exists; inspect before retrying: {backup}')
shutil.copy2(path, backup)
path.write_bytes(src.replace('\n', newline).encode('utf-8'))
print('Updated:', path)
print('Backup: ', backup)
print('Real-data known-zero split uses data.noise_start. Restart the notebook kernel.')
