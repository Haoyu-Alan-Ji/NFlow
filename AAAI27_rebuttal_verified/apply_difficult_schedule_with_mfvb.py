"""Apply per-setting Flow-only difficult schedules and retain MFVB in all tasks.

Place in AAAI27_rebuttal_verified and run:
    python apply_difficult_schedule_with_mfvb.py

No edits to Python/, MFVB, original ESS, data.py, Poisson likelihood or PROFILES.
"""
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent
PATH = ROOT / 'rebuttal27' / 'runner.py'
MARKER = '# FLOW_ONLY_DIFFICULT_V1'


def function_block(source, name):
    match = re.search(rf'(?ms)^def {re.escape(name)}\(.*?(?=^def |\Z)', source)
    if match is None:
        raise RuntimeError(f'Cannot find {name}() in runner.py; nothing was modified.')
    return match


def replace_block(source, name, fn):
    match = function_block(source, name)
    return source[:match.start()] + fn(match.group(0)) + source[match.end():]


def add_parameter(block, name):
    boundary = block.find('):\n')
    if boundary < 0:
        raise RuntimeError('Unrecognized function signature; nothing was modified.')
    if re.search(r'\b' + name + r'\b', block[:boundary]):
        return block
    return block[:boundary] + ',' + name + '=None' + block[boundary:]


def patch_fit_one(block):
    block = add_parameter(block, 'flow_overrides')
    if '# FLOW_ONLY_FIT_V1' not in block:
        needle = re.compile(r'^(\s*)c\s*=\s*PROFILES\[profile\][ \t]*$', re.M)
        matches = list(needle.finditer(block))
        if len(matches) != 1:
            raise RuntimeError('Cannot locate the Flow profile read in fit_one().')
        m = matches[0]
        indent = m.group(1)
        # m.group(1) can include a preceding newline, so keep only the line indent.
        indent = indent.rsplit('\n', 1)[-1]
        replacement = ('c=PROFILES[profile]\n'
                       + indent + '# FLOW_ONLY_FIT_V1: override only the Flow schedule, never MFVB.\n'
                       + indent + 'if flow_overrides:\n'
                       + indent + '    c={**c, **flow_overrides}')
        block = block[:m.start()] + indent + replacement + block[m.end():]
    return block


def patch_run_dataset(block):
    block = add_parameter(block, 'flow_overrides')
    if 'flow_overrides=flow_overrides' not in block:
        needle = re.compile(r'mfvb_restarts\s*=\s*mfvb_restarts\s*\)\)')
        if len(needle.findall(block)) != 1:
            raise RuntimeError('Cannot find fit_one() call in run_dataset().')
        block = needle.sub('mfvb_restarts=mfvb_restarts,flow_overrides=flow_overrides))', block, count=1)
    return block


def patch_run_difficult(block):
    if MARKER in block:
        return block
    # Only replace the old list-comprehension, leaving the existing method list,
    # active_layout, profile/tau, MCMC, and MFVB budget untouched.
    pattern = re.compile(
        r'^[ \t]*parts\s*=\s*\[run_dataset\((synthetic\(seed,s(?:,active_layout=active_layout)?\)),methods,\*\*kw\) for s in settings\][ \t]*$',
        re.M,
    )
    found = list(pattern.finditer(block))
    if len(found) != 1:
        raise RuntimeError('Unrecognized run_difficult() body; no files changed.')
    call = found[0].group(1).replace('seed,s', 'seed,setting', 1)
    indent = '    '
    replacement = '''    # FLOW_ONLY_DIFFICULT_V1: per-setting RAT/odd-even/thinner configuration.
    specs = {
        'weak_signal': dict(depth=16, n_anneal_stages=6,
                            min_stage_epochs=100, max_stage_epochs=200),
        'low_snr': dict(depth=32, n_anneal_stages=8,
                        min_stage_epochs=200, max_stage_epochs=400,
                        base_lr=1e-4, stage_lr_decay=0.8),
        'p_gt_n': dict(depth=64, n_anneal_stages=10,
                       min_stage_epochs=500, max_stage_epochs=1000,
                       base_lr=5e-5, stage_lr_decay=0.7),
    }
    parts = []
    suite_name = '_'.join(str(item) for item in settings)
    for setting in settings:
        setting = 'p_gt_n' if setting in ('hd', 'high_dim') else setting
        spec = specs.get(setting)
        flow_depth = spec['depth'] if spec is not None else int(depth)
        flow_only = {key: val for key, val in spec.items() if key != 'depth'} if spec else None
        chosen = [(method, flow_depth if method != 'mfvb' else old_depth)
                  for method, old_depth in methods]
        print(f'[difficult] {setting}: flow_depth={flow_depth}, flow_overrides={flow_only}, '
              f'mfvb_epochs={kw.get("mfvb_epochs", 600)} (unchanged)', flush=True)
        parts.append(run_dataset(__SYNTH__, chosen, flow_overrides=flow_only, **kw))'''
    replacement = replacement.replace('__SYNTH__', call)
    block = block[:found[0].start()] + replacement + block[found[0].end():]
    # New filename: preserve any prior depth-8 results from earlier experiments.
    oldname = re.compile(r"f(['\"])difficult_4methods_seed\{seed\}")
    block, count = oldname.subn(lambda m: 'f' + m.group(1) + 'difficult_4methods_custom_schedule_{suite_name}_seed{seed}', block)
    if count != 1:
        raise RuntimeError('Cannot locate difficult output filename; no files changed.')
    return block


def patch_restore_mfvb(block, name):
    # Works on both the user's unmodified code and on a prior RAT-only patch.
    mfvb = re.compile(r"\(\s*['\"]mfvb['\"]\s*,\s*0\s*\)")
    if mfvb.search(block):
        return block
    rat = re.compile(r"\(\s*['\"]rat['\"]\s*,\s*(?:depth|8|68)\s*\)")
    matches = list(rat.finditer(block))
    if len(matches) != 1:
        raise RuntimeError(f'Cannot uniquely restore MFVB in {name}(); no files changed.')
    at = matches[0].start()
    return block[:at] + "('mfvb',0)," + block[at:]

def main():
    if not PATH.is_file():
        raise FileNotFoundError(PATH)
    original = PATH.read_bytes()
    eol = '\r\n' if b'\r\n' in original else '\n'
    source = original.decode('utf-8').replace('\r\n', '\n')
    revised = source
    revised = replace_block(revised, 'fit_one', patch_fit_one)
    revised = replace_block(revised, 'run_dataset', patch_run_dataset)
    revised = replace_block(revised, 'run_difficult', patch_run_difficult)
    for name in ('run_poisson', 'run_boston', 'run_gse'):
        revised = replace_block(revised, name, lambda b, n=name: patch_restore_mfvb(b, n))
    compile(revised, str(PATH), 'exec')
    # Structural sanity checks, before writing.
    assert MARKER in revised and '# FLOW_ONLY_FIT_V1' in revised
    assert re.search(r'if\s+flow_overrides\s*:', function_block(revised, 'fit_one').group(0))
    if source == revised:
        print('Already applied; no changes made.')
        return
    backup = PATH.with_name('runner.py.before_difficult_schedule_with_mfvb')
    count = 1
    while backup.exists():
        backup = PATH.with_name(f'runner.py.before_difficult_schedule_with_mfvb_{count}')
        count += 1
    shutil.copy2(PATH, backup)
    PATH.write_bytes(revised.replace('\n', eol).encode('utf-8'))
    print('Updated:', PATH)
    print('Backup:', backup)
    print('Difficult: weak_signal K16; low_snr K32; p_gt_n K64. Only Flow overrides applied.')
    print('Supplemental: Poisson/Boston/GSE include both MFVB and RAT (and MCMC when enabled).')
    print('All existing Pilot tau, MFVB budgets, reference ESS, and other tasks unchanged.')
    print('Restart the Jupyter kernel, then rerun only the needed difficult settings.')


if __name__ == '__main__':
    main()
