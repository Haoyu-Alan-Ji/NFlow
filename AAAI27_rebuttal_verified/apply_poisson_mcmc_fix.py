"""Apply only Poisson ESS likelihood/progress and incremental result-saving edits.
Run in the AAAI27_rebuttal_verified project root. No original R files are modified.
"""
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent
BRIDGE = ROOT / 'rebuttal27' / 'r_bridge.py'
RUNNER = ROOT / 'rebuttal27' / 'runner.py'


def patch_bridge(s):
    old_lik = "    'poisson': '''    eta <- as.numeric(X %*% theta)\n    sum(Y * eta - exp(eta) - lgamma(Y + 1))''',"
    new_lik = "    'poisson': '''    sum(theta * XTy) - sum(exp(as.numeric(X %*% theta)))''',"
    if new_lik in s:
        return s, False
    if s.count(old_lik) != 1:
        raise RuntimeError('Unrecognized Poisson likelihood in r_bridge.py; no files changed.')
    s = s.replace(old_lik, new_lik, 1)
    old_source = """        if source.count(pattern) != 1:
            raise RuntimeError('Expected unique Gaussian likelihood block not found in untouched R file.')
        script = folder / f'run_original_ESS_{data.family}_likelihood_extension.R'
        script.write_bytes(source.replace(pattern, replacement, 1))
"""
    new_source = """        if source.count(pattern) != 1:
            raise RuntimeError('Expected unique Gaussian likelihood block not found in untouched R file.')
        source = source.replace(pattern, replacement, 1)
        if data.family == 'poisson':
            # Exact Poisson log-likelihood up to a constant independent of theta.
            # Precompute X'Y once rather than evaluating Y*eta and lgamma(Y+1) at every ESS proposal.
            anchor = b'  L.exa <- function(b) {'
            if source.count(anchor) != 1:
                raise RuntimeError('Expected unique original R likelihood function not found.')
            source = source.replace(anchor, b'  XTy <- as.numeric(crossprod(X, Y))' + line_end + line_end + anchor, 1)
            # Progress only: preserve all draws, proposal updates, and acceptance decisions.
            loop = b'  for (i in seq_len(N)) {'
            if source.count(loop) != 1:
                raise RuntimeError('Expected unique ESS iteration loop not found.')
            progress = (b'  for (i in seq_len(N)) {' + line_end
                        + b'    if (i == 1L || i %% 100L == 0L || i == N) {' + line_end
                        + b'      cat(sprintf("[ESS poisson] iteration %d/%d\\\\n", i, N), file=stderr())' + line_end
                        + b'    }' + line_end)
            source = source.replace(loop, progress, 1)
        script = folder / f'run_original_ESS_{data.family}_likelihood_extension.R'
        script.write_bytes(source)
"""
    if s.count(old_source) != 1:
        raise RuntimeError('Unrecognized generated-R-script block; no files changed.')
    s = s.replace(old_source, new_source, 1)
    old_print = "    print('[MCMC] fresh original R ESS:', data.family, f'N={n_iter}', f'burn={burn}', f'beta_eps={beta_eps}')"
    new_print = """    print('[MCMC] fresh original R ESS:', data.family, f'N={n_iter}', f'burn={burn}', f'beta_eps={beta_eps}', flush=True)
    if data.family == 'poisson':
        print(f'[MCMC] Poisson ESS: {n_iter:,} iterations x {2*p+1:,} coordinates; it may be slow at high p.', flush=True)"""
    if s.count(old_print) != 1:
        raise RuntimeError('Unrecognized ESS invocation print block; no files changed.')
    s = s.replace(old_print, new_print, 1)
    return s, True


def patch_runner(s):
    a = s.find('def run_poisson(')
    b = s.find('\ndef run_boston(', a)
    if a < 0 or b < 0:
        raise RuntimeError('Cannot locate run_poisson() boundaries; no files changed.')
    old = s[a:b]
    if 'parts.append(run_dataset(' in old:
        return s, False
    expr = re.search(r'^    parts=\[(run_dataset\(.*\)) for s in settings\]$', old, re.M)
    out = re.search(r"return save\(pd\.concat\(parts,ignore_index=True\),(f['\"]poisson_seed[^\n]+?['\"]),kw\.get\('output'\)\)", old)
    if not expr or not out:
        raise RuntimeError('Unrecognized run_poisson() body; no files changed.')
    head = old.splitlines(keepends=True)[0]
    middle = old[len(head):]
    suffix = next((line for line in middle.splitlines(keepends=True) if line.startswith('    suffix=')), '')
    filename = out.group(1)
    new = (head + suffix + '    parts=[]\n'
           + '    for s in settings:\n'
           + '        parts.append(' + expr.group(1) + ')\n'
           + '        save(pd.concat(parts,ignore_index=True),' + filename + ",kw.get('output'))\n"
           + '    return pd.concat(parts,ignore_index=True)\n')
    return s[:a] + new + s[b:], True


def read_src(path):
    raw = path.read_bytes()
    end = b'\r\n' if b'\r\n' in raw else b'\n'
    return raw.decode('utf-8').replace('\r\n', '\n'), end


def main():
    sources = [(BRIDGE, patch_bridge), (RUNNER, patch_runner)]
    changes = []
    for path, func in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
        content, ending = read_src(path)
        revised, changed = func(content)
        compile(revised, str(path), 'exec')
        changes.append((path, revised.replace('\n', ending.decode()).encode('utf-8'), changed))
    for path, contents, changed in changes:
        if changed:
            shutil.copy2(path, path.with_suffix(path.suffix + '.before_poisson_fix'))
            path.write_bytes(contents)
        print(f'{"updated" if changed else "already patched"}: {path}')
    print('Original R ESS, Flow, MFVB, generator, and evaluation modules were not modified.')
    print('Restart the Jupyter kernel before rerunning the Poisson task.')


if __name__ == '__main__':
    main()
