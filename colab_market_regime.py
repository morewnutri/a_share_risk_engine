"""Paste this entire script into one Google Colab cell. No Drive required."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from IPython.display import HTML, Markdown, display

REPO = Path('/content/a_share_risk_v22')
URL = 'https://github.com/morewnutri/a_share_risk_engine.git'
VENV = Path('/content/a_share_risk_v22_env')
RUN_LEGACY = False
ENABLE_EASTMONEY = False
FRED_API_KEY = ''

def run(args, cwd=None, env=None, timeout=600, log_path=None):
    print('>>>', ' '.join(str(a) for a in args), flush=True)
    result = subprocess.run([str(a) for a in args], cwd=cwd, env=env,
                            text=True, encoding='utf-8', errors='replace',
                            capture_output=True, timeout=timeout)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if log_path is None or result.returncode:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
    elif result.stderr:
        print(result.stderr)
    result.check_returncode()
    return result

if not REPO.exists():
    run(['git', 'clone', '--depth', '1', '--branch', 'main', URL, REPO])
else:
    run(['git', 'pull', '--ff-only', 'origin', 'main'], cwd=REPO)
env = os.environ.copy()
for key in ('PYTHONPATH', 'PYTHONHOME'):
    env.pop(key, None)
env['PYTHONNOUSERSITE'] = '1'
env['PYTHONIOENCODING'] = 'utf-8'
env['ASHARE_ENABLE_EASTMONEY'] = '1' if ENABLE_EASTMONEY else '0'
if FRED_API_KEY.strip():
    env['FRED_API_KEY'] = FRED_API_KEY.strip()
else:
    env.pop('FRED_API_KEY', None)
py = VENV / 'bin/python'
if not py.exists():
    run([sys.executable, '-m', 'venv', '--without-pip', VENV], env=env)
req = REPO / 'requirements.txt'
marker = VENV / '.requirements_hash'
digest = hashlib.sha256(req.read_bytes()).hexdigest()
if not marker.exists() or marker.read_text() != digest:
    run([sys.executable, '-m', 'pip', '--python', py, 'install', '-q', '-r', req], env=env)
    run([sys.executable, '-m', 'pip', '--python', py, 'check'], env=env)
    marker.write_text(digest)
run([py, '-c', 'import numpy,pandas,akshare,exchange_calendars; print("numpy",numpy.__version__,"pandas",pandas.__version__,"akshare",akshare.__version__,"calendar",exchange_calendars.__version__)'], env=env)
run([py, 'market_regime_v2.py', '--self-test'], cwd=REPO, env=env, timeout=60)
output = REPO / 'output'
output.mkdir(parents=True, exist_ok=True)
for filename in ('market_regime.json', 'market_regime_report.html',
                 'market_regime_replay_20d.csv', 'market_regime_calculation_source.py.txt',
                 'market_regime_console.log'):
    (output / filename).unlink(missing_ok=True)
run([py, 'market_regime_v2.py'], cwd=REPO, env=env, timeout=300,
    log_path=output / 'market_regime_console.log')
report = json.loads((output / 'market_regime.json').read_text(encoding='utf-8'))
html_path = output / 'market_regime_report.html'
if not html_path.exists():
    raise RuntimeError('Structured report missing; inspect market_regime_console.log.')
display(HTML(html_path.read_text(encoding='utf-8')))
print('本次输出目录:', output)
for p in sorted(output.glob('market_regime*')):
    print(p.name, f'({p.stat().st_size:,} bytes)')
if RUN_LEGACY:
    run([py, '-c', 'import a_share_risk_engine as legacy; legacy.run()'], cwd=REPO, env=env, timeout=300)
    display(Markdown('旧版外部风险输出仅供诊断，不覆盖新版数据冻结状态。'))
