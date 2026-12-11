"""Tables, figures and quoted numbers for the final report (report/phase2.tex).

Reads only the committed summaries, frozen configs and cost profiles under
runs/phase2/. Runs without the model or a GPU, and does not import phase1/ or
phase2/, so it cannot disturb the campaign lock.

    .venv/bin/python scripts/phase2/8_final_report.py

Writes:
    report/generated/*.tex       table bodies that phase2.tex \\input{}s
    report/figures/p2_*.pdf      the four figures
    report/phase2_numbers.md     every number the prose quotes, with its source
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs' / 'phase2'
GEN = ROOT / 'report' / 'generated'
FIG = ROOT / 'report' / 'figures'

M4 = {'name': 'M4', 'main': '2_m4_campaign', 'frontier': '3_m4_frontier/eval',
      'ratemix': '4_m4_rate_mix/sensitivity', 'arrival': {'scaled:0.5': '0.5x', 'scaled:1': '1x', 'scaled:2': '2x'},
      'base_arrival': 'scaled:1'}
T4 = {'name': 'T4', 'main': '5_t4_campaign', 'frontier': '6_t4_frontier/eval',
      'ratemix': '7_t4_rate_mix/sensitivity', 'arrival': {'scaled:1.75': '0.5x', 'scaled:3.5': '1x', 'scaled:7': '2x'},
      'base_arrival': 'scaled:3.5'}
MAIN_WL, MIX = 'f1eabd', {'e33421': 'short-heavy', '61eb92': 'long-heavy'}
CONDITIONS = ['0.5x', '1x', '2x', 'short-heavy', 'long-heavy']
FIFO, BF, B2F, JOINT, JC, CACHE, QUEUE, TTL, AFF = (
    'fifo', 'best-fixed', 'affinity-fixed-best', 'joint', 'joint-checkpoint', 'cache', 'queue', 'fixed-ttl', 'affinity')

# Validated with the dataviz skill's validate_palette.js (light surface, 4 slots).
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'

NOTES: list[str] = []


def note(section: str, text: str) -> None:
    NOTES.append(f'- **{section}:** {text}')


def runs(path: str) -> pd.DataFrame:
    frame = pd.read_csv(RUNS / path / 'summary' / 'run_summary.csv')
    frame['wl'] = frame['workload_hash'].str[:6]
    return frame


def paired(path: str, name: str) -> pd.DataFrame:
    frame = pd.read_csv(RUNS / path / 'summary' / name)
    frame['wl'] = frame['workload_hash'].str[:6]
    return frame[frame['eligible_seeds'] > 0]


def seed_mean(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Average trials within a seed, then give every seed equal weight."""
    return frame.groupby(['policy_label', 'seed'])[columns].mean().groupby('policy_label').mean()


def ratio(frame: pd.DataFrame, policy: str, baseline: str, **where) -> pd.Series | None:
    rows = frame[(frame['policy_label'] == policy) & (frame['baseline'] == baseline)]
    for key, value in where.items():
        rows = rows[rows[key] == value]
    return rows.iloc[0] if len(rows) else None


def ci(row: pd.Series | None, what: str = 'jct') -> str:
    if row is None:
        return '--'
    return f"{row[f'{what}_ratio']:.2f} [{row[f'{what}_ratio_ci_low']:.2f}, {row[f'{what}_ratio_ci_high']:.2f}]"


def write(name: str, lines: list[str]) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / name).write_text('\n'.join(lines) + '\n')


# ---------------------------------------------------------------- cost table

def costs() -> None:
    private, shared = 1837, 4891  # median private part of a task's last prompt; shared prefix (docs/phase2/1_PLAN.md 2.2)
    rows, values = [], {}
    for platform in (M4, T4):
        profile = json.loads((RUNS / platform['main'] / 'profiles' / 'profile.json').read_text())
        pre, dec = profile['prefill']['1']['seconds_per_token'], profile['decode']['seconds_per_token']
        save, restore = profile['save']['seconds_per_token'], profile['restore']['seconds_per_token']
        slot = private + shared
        values[platform['name']] = {
            'prefill_ms': 1000 * pre, 'decode_ms': 1000 * dec, 'recompute_private_s': private * pre,
            'recompute_8k_s': 8192 * pre, 'save_s': slot * save, 'restore_s': slot * restore,
            'ratio': private * pre / (slot * (save + restore)),
            'wait_median_s': statistics.median(profile['waits_s']), 'waits': len(profile['waits_s'])}
    m, t = values['M4'], values['T4']
    eval_runs = {'M4': runs('2_m4_campaign/eval'), 'T4': runs('5_t4_campaign/eval')}
    io = {}
    for name, frame in eval_runs.items():
        jc = frame[frame['policy_label'] == JC]
        io[name] = jc['io_s'].sum() / jc['saves'].sum()
    rows = [
        ('Prefill, ms per token', f"{m['prefill_ms']:.2f}", f"{t['prefill_ms']:.2f}"),
        ('Decode, ms per token', f"{m['decode_ms']:.0f}", f"{t['decode_ms']:.0f}"),
        ('Recompute an 8,192-token history, s', f"{m['recompute_8k_s']:.0f}", f"{t['recompute_8k_s']:.1f}"),
        (f'Recompute {private:,} private tokens, s', f"{m['recompute_private_s']:.1f}", f"{t['recompute_private_s']:.2f}"),
        (f'Save a {private + shared:,}-token slot, s', f"{m['save_s']:.2f}", f"{t['save_s']:.2f}"),
        ('Restore it, s', f"{m['restore_s']:.2f}", f"{t['restore_s']:.2f}"),
        ('Recompute / (save + restore)', f"{m['ratio']:.0f}", f"{t['ratio']:.1f}"),
        ('Save + restore measured in eval runs, s', f"{io['M4']:.2f}", f"{io['T4']:.2f}"),
        ('Median tool wait, s', f"{m['wait_median_s']:.1f}", f"{t['wait_median_s']:.1f}"),
    ]
    write('tab_costs.tex', [f'{a} & {b} & {c} \\\\' for a, b, c in rows])
    note('Table 1', '; '.join(f'{a}: M4 {b}, T4 {c}' for a, b, c in rows)
         + f". Probe profiles `runs/phase2/*/profiles/profile.json`; {m['waits']} dev waits per platform.")


# ------------------------------------------------------- freeze and dev table

def frozen(platform: dict) -> dict:
    return json.loads((RUNS / platform['main'] / 'manifests' / 'frozen.json').read_text())


def dev_table() -> None:
    columns = ['jobs_per_min', 'jct_mean_s', 'slowdown_p95', 'slowdown_short_mean', 'wasted_prefill_fraction', 'max_admission_wait_s']
    wanted = [('fifo', 'FIFO, no cap'), ('fixed-k2-j4', 'Cap $J{=}4$'), ('fixed-k2-j3', 'Cap $J{=}3$'), ('fixed-k2-j2', 'Cap $J{=}2$'),
              ('affinity-fixed-j2', 'Cap $J{=}2$ + affinity'), ('fixed-k1-j1', 'Cap $J{=}1$, $K{=}1$')]
    tables = {p['name']: seed_mean(runs(p['main'] + '/dev'), columns) for p in (M4, T4)}
    lines = []
    for label, text in wanted:
        cells = []
        for name in ('M4', 'T4'):
            table = tables[name]
            if label in table.index:
                row = table.loc[label]
                cells += [f"{row['jobs_per_min']:.2f}", f"{row['jct_mean_s']:.0f}", f"{row['slowdown_short_mean']:.1f}", f"{row['max_admission_wait_s']:.0f}"]
            else:
                cells += ['--'] * 4
        lines.append(f"{text} & " + ' & '.join(cells) + ' \\\\')
    write('tab_dev.tex', lines)
    for name in ('M4', 'T4'):
        table = tables[name].round(3)
        note(f'Dev selection, {name}', '; '.join(
            f"{label} {table.loc[label, 'jobs_per_min']:.3f} tasks/min, JCT {table.loc[label, 'jct_mean_s']:.1f} s, short slowdown "
            f"{table.loc[label, 'slowdown_short_mean']:.2f}, P95 slowdown {table.loc[label, 'slowdown_p95']:.2f}, max admission wait "
            f"{table.loc[label, 'max_admission_wait_s']:.0f} s" for label in table.index if label in dict(wanted) or label.startswith(('joint', 'cache', 'ttl'))))
    for platform in (M4, T4):
        config = frozen(platform)
        note(f"Frozen config, {platform['name']}", f"final = `{config['final_label']}`; " + '; '.join(config['notes']))


# ------------------------------------------------------------- main eval table

EVAL_COLUMNS = ['jobs_per_min', 'jct_mean_s', 'p50_s', 'p95_s', 'slowdown_p95', 'slowdown_short_mean', 'slowdown_long_mean',
                'full_history_hit_rate', 'wasted_prefill_fraction', 'max_admission_wait_s', 'evictions', 'saves',
                'decision_cpu_s', 'io_s', 'makespan_s', 'peak_server_rss_gib', 'min_system_available_gib',
                'swap_out_delta_mib', 'gpu_memory_used_mib', 'output_match_rate']


def eval_table() -> None:
    rows_for = {
        'M4': [(FIFO, 'FIFO'), (BF, 'Cap $J{=}2$ (best fixed)'), (B2F, 'Cap $J{=}2$ + affinity (B2F)'), (AFF, 'Affinity only'),
               (TTL, 'Fixed TTL, 15 s'), (QUEUE, 'Queue only'), (CACHE, 'Cost lease only'), (JOINT, 'Joint$^\\star$'),
               (JC, 'Joint + checkpoints')],
        'T4': [(FIFO, 'FIFO (best fixed)'), (AFF, 'Affinity only'), (TTL, 'Fixed TTL, 10 s'), (QUEUE, 'Queue only'),
               (CACHE, 'Cost lease only$^\\star$'), (JOINT, 'Joint'), (JC, 'Joint + checkpoints')],
    }
    lines = []
    for platform in (M4, T4):
        name = platform['name']
        frame = runs(platform['main'] + '/eval')
        t0 = seed_mean(frame[frame['trial'] == 0], EVAL_COLUMNS)
        pairs = paired(platform['main'] + '/eval', 'paired_t0.csv')
        rate = platform['base_arrival'].replace('scaled:', '')
        offered = f"{rate} task per minute offered" if rate == '1' else f"{rate} tasks per minute offered"
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{name}, {offered}}}}} \\\\")
        for label, text in rows_for[name]:
            row = t0.loc[label]
            versus = '1' if label == FIFO else ci(ratio(pairs, label, FIFO))
            wait = f"{row['max_admission_wait_s']:.0f}"
            lines.append(' & '.join([
                text, f"{row['jobs_per_min']:.2f}", f"{row['jct_mean_s']:.0f}", f"{row['p50_s']:.0f}", f"{row['p95_s']:.0f}", versus,
                f"{row['slowdown_p95']:.1f}", f"{row['slowdown_short_mean']:.1f} / {row['slowdown_long_mean']:.1f}",
                f"{100 * row['wasted_prefill_fraction']:.0f}", wait]) + ' \\\\')
        if name == 'M4':
            lines.append('\\midrule')
        note(f'Eval T0, {name}', '; '.join(
            f"{label}: {t0.loc[label, 'jobs_per_min']:.3f} tasks/min, JCT {t0.loc[label, 'jct_mean_s']:.1f} s, P50 {t0.loc[label, 'p50_s']:.0f} s, P95 {t0.loc[label, 'p95_s']:.0f} s, "
            f"P95 slowdown {t0.loc[label, 'slowdown_p95']:.2f}, wasted prefill {t0.loc[label, 'wasted_prefill_fraction']:.2f}, "
            f"hit {t0.loc[label, 'full_history_hit_rate']:.2f}, evictions {t0.loc[label, 'evictions']:.0f}, saves {t0.loc[label, 'saves']:.1f}"
            for label, _ in rows_for[name]))
        conf = paired(platform['main'] + '/eval', 'paired_confirmatory.csv')
        note(f'Eval confirmatory (trials 0 and 1), {name}', '; '.join(
            f"{r['policy_label']} vs {r['baseline']}: JCT {ci(r)}, throughput {ci(r, 'throughput')}" for _, r in conf.iterrows()))
        note(f'Eval T0 pairs, {name}', '; '.join(
            f"{r['policy_label']} vs {r['baseline']}: JCT {ci(r)}, throughput {ci(r, 'throughput')}" for _, r in pairs.iterrows()
            if r['policy_label'] in (JOINT, JC, CACHE, QUEUE, AFF, TTL, B2F, BF) and r['baseline'] in (FIFO, BF, B2F)))
        everything = seed_mean(frame, EVAL_COLUMNS)
        cpu = (everything['decision_cpu_s'] / everything['makespan_s']).drop(index=['isolated'], errors='ignore')
        jc = frame[frame['policy_label'] == JC]
        standard = frame[~frame['policy_label'].isin(['ram-cache'])]
        ram = frame[frame['policy_label'] == 'ram-cache']
        note(f'Resources and overhead, {name}',
             f"{len(frame)} eval runs, {int(frame['submitted'].sum())} tasks submitted, {int(frame['completed'].sum())} completed, "
             f"{int(frame['failed'].sum())} failed; peak server RSS {standard['peak_server_rss_gib'].min():.2f}-{standard['peak_server_rss_gib'].max():.2f} GiB "
             f"(RAM-cache row {ram['peak_server_rss_gib'].min():.2f}-{ram['peak_server_rss_gib'].max():.2f} GiB); min system available "
             f"{standard['min_system_available_gib'].min():.2f} GiB; max swap-out {frame['swap_out_delta_mib'].max():.0f} MiB; GPU memory "
             f"{frame['gpu_memory_used_mib'].max()} MiB; decision CPU at most {100 * cpu.max():.3f}% of makespan ({cpu.idxmax()}); "
             f"joint-checkpoint I/O {100 * jc['io_s'].sum() / jc['makespan_s'].sum():.1f}% of makespan, saves per run "
             f"{sorted(int(x) for x in jc['saves'])}, {jc['io_s'].sum() / jc['saves'].sum():.2f} s per save+restore; output match to isolated "
             f"{everything['output_match_rate'].drop(index=['isolated', 'ram-cache'], errors='ignore').min():.2f}-"
             f"{everything['output_match_rate'].drop(index=['isolated', 'ram-cache'], errors='ignore').max():.2f}.")
    write('tab_eval.tex', lines)


# ------------------------------------------------------ frontier (heavy seeds)

def long_task_metrics(jobs: pd.DataFrame) -> pd.DataFrame:
    """Compute per-run metrics from completed long tasks and their own references."""
    required = {'run_id', 'task_class', 'status', 'slowdown', 'latency_s', 'isolated_s'}
    missing = required.difference(jobs.columns)
    if missing:
        raise ValueError(f'Missing long-task metric columns: {sorted(missing)}')
    tasks = jobs[(jobs['task_class'] == 'long') & (jobs['status'] == 'ok')].copy()
    tasks['contention_delay_s'] = tasks['latency_s'] - tasks['isolated_s']
    return tasks.groupby('run_id').agg(
        count=('slowdown', 'size'),
        slowdown_mean=('slowdown', 'mean'),
        contention_p95_s=('contention_delay_s', lambda values: values.quantile(0.95)),
    )


def frontier() -> dict:
    points, lines = {}, []
    for platform, base, policies in ((M4, B2F, (B2F, JOINT, JC)), (T4, FIFO, (FIFO, JOINT, JC))):
        frame = runs(platform['frontier'])
        jobs = pd.read_csv(RUNS / platform['frontier'] / 'summary' / 'jobs.csv')
        long_tasks = long_task_metrics(jobs)
        name, points[platform['name']] = platform['name'], []
        text = {B2F: 'Cap $J{=}2$ + affinity', FIFO: 'FIFO', JOINT: 'Joint', JC: 'Joint + checkpoints'}
        for seed in sorted(frame['seed'].unique()):
            cell = frame[frame['seed'] == seed].set_index('policy_label')
            for policy in policies:
                row = cell.loc[policy]
                if row['run_id'] not in long_tasks.index:
                    raise ValueError(f"No completed long tasks for {row['run_id']}")
                long_row = long_tasks.loc[row['run_id']]
                saves = '--' if policy != JC else f"{row['saves']:.0f}"
                lines.append(' & '.join([name, str(seed), text[policy], f"{row['jobs_per_min']:.2f}", f"{row['jct_mean_s']:.0f}",
                                         f"{row['slowdown_p95']:.1f}", f"{row['slowdown_short_mean']:.1f}",
                                         f"{long_row['slowdown_mean']:.1f}", f"{long_row['contention_p95_s']:.0f}",
                                         f"{row['max_admission_wait_s']:.0f}", f"{100 * row['wasted_prefill_fraction']:.0f}", saves]) + ' \\\\')
                if policy != base:
                    points[name].append({'seed': int(seed), 'policy': policy,
                                         'jct': row['jct_mean_s'] / cell.loc[base, 'jct_mean_s'],
                                         'p95sd': row['slowdown_p95'] / cell.loc[base, 'slowdown_p95'],
                                         'short': row['slowdown_short_mean'] / cell.loc[base, 'slowdown_short_mean']})
        if name == 'M4':
            lines.append('\\midrule')
        pairs = paired(platform['frontier'], 'paired_t0.csv')
        note(f'Frontier seeds, {name}', '; '.join(
            f"S{p['seed']} {p['policy']}/{base}: JCT {p['jct']:.3f}, P95 slowdown {p['p95sd']:.3f}, short slowdown {p['short']:.3f}"
            for p in points[name]) + '. Pooled: ' + '; '.join(
            f"{r['policy_label']} vs {r['baseline']} JCT {ci(r)}" for _, r in pairs.iterrows()))
        note(f'Long-task metrics, {name} heavy seeds',
             f"Source: `runs/phase2/{platform['frontier']}/summary/jobs.csv`; "
             'P95 is computed over each long task\'s JCT minus its own isolated time. ' + '; '.join(
                 f"S{int(row['seed'])} {row['policy_label']}: n={int(long_tasks.loc[row['run_id'], 'count'])}, "
                 f"mean slowdown {long_tasks.loc[row['run_id'], 'slowdown_mean']:.3f}, "
                 f"P95 contention delay {long_tasks.loc[row['run_id'], 'contention_p95_s']:.3f} s"
                 for _, row in frame.iterrows()))
    write('tab_frontier.tex', lines)
    return points


# ----------------------------------------------- arrival rate and workload mix

def load_cells(platform: dict) -> pd.DataFrame:
    main = runs(platform['main'] + '/eval')
    main = main[main['trial'] == 0]
    extra = runs(platform['ratemix'])
    frame = pd.concat([main, extra], ignore_index=True)
    frame = frame[frame['gap_mode'] == 'lognormal:2:1']

    def condition(row):
        if row['wl'] in MIX:
            return MIX[row['wl']] if row['arrival'] == platform['base_arrival'] else None
        return platform['arrival'].get(row['arrival']) if row['wl'] == MAIN_WL else None

    frame['condition'] = frame.apply(condition, axis=1)
    frame = frame[frame['condition'].notna() & ~frame['on_battery'].fillna(False).astype(bool)]
    return frame


def load() -> dict:
    series = {'M4': [(B2F, 'cap J=2 + affinity'), (JOINT, 'joint'), (JC, 'joint + checkpoints')],
              'T4': [(JOINT, 'joint'), (JC, 'joint + checkpoints')]}
    out, lines = {}, []
    for platform in (M4, T4):
        name = platform['name']
        frame = load_cells(platform)
        out[name] = {}
        for policy, _ in series[name]:
            out[name][policy] = {}
            for cond in CONDITIONS:
                cell = frame[frame['condition'] == cond]
                base = cell[cell['policy_label'] == FIFO].set_index('seed')['jct_mean_s']
                mine = cell[cell['policy_label'] == policy].set_index('seed')['jct_mean_s']
                per_seed = (mine / base).dropna()
                out[name][policy][cond] = {int(seed): float(value) for seed, value in per_seed.items()}
        label = {B2F: 'Cap $J{=}2$ + affinity', JOINT: 'Joint', JC: 'Joint + checkpoints'}
        for policy, _ in series[name]:
            cells = []
            for cond in CONDITIONS:
                values = list(out[name][policy][cond].values())
                cells.append(f"{min(values):.2f}--{max(values):.2f}" if values else '--')
            lines.append(f"{name} & {label[policy]} & " + ' & '.join(cells) + ' \\\\')
        if name == 'M4':
            lines.append('\\midrule')
        note(f'JCT relative to FIFO by condition, {name} (per seed 1101/1102/1103, trial 0)', '; '.join(
            f"{policy} {cond}: " + '/'.join(f'{v:.2f}' for v in out[name][policy][cond].values())
            for policy, _ in series[name] for cond in CONDITIONS))
        pairs = paired(platform['ratemix'], 'paired_t0.csv')
        note(f'Rate/mix pooled pairs, {name}', '; '.join(
            f"{MIX.get(r['wl'], platform['arrival'].get(r['arrival'], r['arrival']))} {r['policy_label']} vs {r['baseline']}: JCT {ci(r)}"
            for _, r in pairs.iterrows() if r['baseline'] in (FIFO, B2F)))
    write('tab_load.tex', lines)
    return out


# ------------------------------------------------------- tool-wait sensitivity

def gaps() -> None:
    lines = []
    for platform, policies in ((M4, [(B2F, 'Cap $J{=}2$ + affinity'), (JOINT, 'Joint$^\\star$'), (TTL, 'Fixed TTL')]),
                               (T4, [(CACHE, 'Cost lease$^\\star$'), (TTL, 'Fixed TTL')])):
        name = platform['name']
        pairs = paired(platform['main'] + '/sensitivity', 'paired_t0.csv')
        frame = runs(platform['main'] + '/sensitivity')
        for policy, text in policies:
            cells = []
            for gap in ('recorded', 'fixed:15'):
                r = ratio(pairs, policy, FIFO, gap_mode=gap)
                rows = frame[(frame['policy_label'] == policy) & (frame['gap_mode'] == gap)]
                cells += [ci(r), f"{rows['evictions'].mean():.0f}"]
            lines.append(f"{name} & {text} & " + ' & '.join(cells) + ' \\\\')
        if name == 'M4':
            lines.append('\\midrule')
        note(f'Tool-wait sensitivity, {name}', '; '.join(
            f"{r['gap_mode']} {r['policy_label']} vs {r['baseline']}: JCT {ci(r)}, throughput {ci(r, 'throughput')}"
            for _, r in pairs.iterrows() if r['baseline'] == FIFO))
    write('tab_gaps.tex', lines)


def mechanisms() -> None:
    """Lease decisions and contention delay: the evidence behind the prose in sections 6.2 and 6.3."""
    for platform in (M4, T4):
        frame = runs(platform['main'] + '/eval')
        for policy in (CACHE, JOINT):
            rows = frame[frame['policy_label'] == policy]
            mean = rows.groupby('seed')[['leases', 'no_leases', 'evictions', 'full_history_hit_rate']].mean().mean()
            share = mean['leases'] / (mean['leases'] + mean['no_leases'])
            note(f"Lease decisions, {platform['name']} eval, {policy}",
                 f"{mean['leases']:.1f} leases and {mean['no_leases']:.1f} refusals per run ({100 * share:.0f}% granted), "
                 f"{mean['evictions']:.1f} evictions, full-history hit {mean['full_history_hit_rate']:.2f}.")
    jobs = pd.read_csv(RUNS / M4['frontier'] / 'summary' / 'jobs.csv')
    jobs = jobs[jobs['status'] == 'completed'] if 'completed' in set(jobs['status']) else jobs
    jobs['delay'] = jobs['latency_s'] - jobs['isolated_s']
    parts = []
    for seed, cell in jobs.groupby('seed'):
        p95 = cell.groupby('policy_label')['delay'].quantile(0.95)
        parts.append(f"S{seed}: cap {p95[B2F]:.0f} s, joint {p95[JOINT]:.0f} s, joint-checkpoint {p95[JC]:.0f} s")
    note('P95 contention delay (JCT minus isolated time), M4 heavy seeds', '; '.join(parts))
    requests = pd.read_csv(RUNS / M4['frontier'] / 'summary' / 'requests.csv')
    for policy in (JOINT, JC):
        missed = requests[(requests['policy_label'] == policy) & (requests['reusable_tokens'] > 0) & ~requests['full_history_hit'].astype(bool)]
        note(f'Tokens recomputed per lost history, M4 heavy seeds, {policy}',
             f"{len(missed)} missed continuations, mean {missed['wasted_prefill'].mean():.0f}, median {missed['wasted_prefill'].median():.0f}, "
             f"max {missed['wasted_prefill'].max():.0f}; median cache_n {missed['cache_n'].median():.0f} (the shared prefix survives).")
    for platform in (M4, T4):
        for probe in ('restore', 'interference'):
            path = RUNS / platform['main'] / 'probes' / probe / 'raw' / 'probes.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            saves = [(row['save_s'], row['snapshot_bytes'] / 2 ** 20) for row in rows if row.get('save_s')]
            stall = max((row.get('stream_max_gap_s') or 0) for row in rows)
            note(f"{probe} probe saves, {platform['name']}", '; '.join(f'{seconds:.2f} s for {size:.0f} MiB ({size / seconds:.0f} MiB/s)' for seconds, size in saves)
                 + (f'. Longest stall of the other slot {stall:.2f} s.' if probe == 'interference' else '.'))
        paths = [platform['main'] + '/dev', platform['main'] + '/eval', platform['main'] + '/sensitivity', platform['frontier'], platform['ratemix']]
        every = pd.concat([runs(path) for path in paths], ignore_index=True)
        standard = every[every['policy_label'] != 'ram-cache']
        t0 = runs(platform['main'] + '/eval')
        match = t0[(t0['trial'] == 0) & ~t0['policy_label'].isin(['isolated', 'ram-cache'])].groupby('policy_label')['output_match_rate'].mean()
        note(f"All campaigns, {platform['name']}",
             f"decision CPU at most {100 * (every['decision_cpu_s'] / every['makespan_s']).max():.4f}% of makespan in any run; standard-run peak RSS "
             f"{standard['peak_server_rss_gib'].min():.2f}-{standard['peak_server_rss_gib'].max():.2f} GiB; min system available "
             f"{standard['min_system_available_gib'].min():.2f} GiB; GPU memory {every['gpu_memory_used_mib'].min()}-{every['gpu_memory_used_mib'].max()} MiB; "
             f"eval trial-0 output match {match.min():.3f}-{match.max():.3f}.")
    for platform, base in ((M4, B2F), (T4, FIFO)):
        frame = runs(platform['frontier'])
        waits = frame[frame['policy_label'] == base]['max_admission_wait_s']
        saves = frame[frame['policy_label'] == JC]['saves']
        note(f"Heavy seeds, {platform['name']}", f"{base} max admission wait {waits.min():.0f}-{waits.max():.0f} s; "
             f"joint-checkpoint saves per run {sorted(int(x) for x in saves)}.")


def counts() -> None:
    for platform in (M4, T4):
        parts, total, jobs, failed = [], 0, 0, 0
        for label, path in (('dev', platform['main'] + '/dev'), ('eval', platform['main'] + '/eval'),
                            ('tool-wait sensitivity', platform['main'] + '/sensitivity'), ('heavy seeds', platform['frontier']),
                            ('rate/mix', platform['ratemix'])):
            frame = runs(path)
            parts.append(f'{label} {len(frame)}')
            total, jobs, failed = total + len(frame), jobs + int(frame['submitted'].sum()), failed + int(frame['failed'].sum())
        note(f"Run counts, {platform['name']}", f"{', '.join(parts)}; {total} runs, {jobs} task replays, {failed} failed.")


# --------------------------------------------------------------------- figures

def style() -> None:
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'legend.fontsize': 7.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
        'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.6, 'axes.axisbelow': True, 'pdf.fonttype': 42, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def figure_frontier(points: dict) -> None:
    look = {JOINT: (AQUA, 'o', 'joint'), JC: (VIOLET, 's', 'joint + checkpoints')}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharex=True, sharey=True)
    titles = {'M4': '(a) M4: relative to the J = 2 cap with affinity', 'T4': '(b) T4: relative to FIFO'}
    for ax, name in zip(axes, ('M4', 'T4')):
        ax.axhline(1, color=AXIS, linewidth=0.8)
        ax.axvline(1, color=AXIS, linewidth=0.8)
        for seed in sorted({p['seed'] for p in points[name]}):
            pair = {p['policy']: p for p in points[name] if p['seed'] == seed}
            ax.plot([pair[JOINT]['jct'], pair[JC]['jct']], [pair[JOINT]['p95sd'], pair[JC]['p95sd']], color=AXIS, linewidth=0.8, zorder=1)
            if name == 'M4':
                ax.annotate(str(seed), (pair[JOINT]['jct'], pair[JOINT]['p95sd']), textcoords='offset points', xytext=(5, 2),
                            fontsize=6.5, color=INK2)
        for policy, (color, marker, label) in look.items():
            mine = [p for p in points[name] if p['policy'] == policy]
            ax.scatter([p['jct'] for p in mine], [p['p95sd'] for p in mine], s=30, color=color, marker=marker,
                       edgecolor='white', linewidth=0.8, zorder=3, label=label)
        ax.scatter([1], [1], s=34, color=INK, marker='x', linewidth=1.2, zorder=3, label='baseline')
        ax.set_title(titles[name])
        ax.set_xlabel('Mean job completion time relative to baseline (lower is faster)')
    axes[0].set_ylabel('P95 slowdown relative to baseline\n(lower is fairer to short tasks)')
    axes[0].set_xlim(0.85, 1.35)
    axes[0].set_ylim(0.40, 1.22)
    axes[1].legend(loc='lower right', frameon=False, handletextpad=0.3, borderaxespad=0.6)
    axes[1].text(1.08, 1.02, 'all six runs within 11%\nof FIFO on both axes', fontsize=7.5, color=INK2, va='bottom')
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(FIG / 'p2_frontier.pdf')
    plt.close(fig)


def figure_load(data: dict) -> None:
    look = {B2F: (ORANGE, 'D', 'cap J = 2 + affinity'), JOINT: (AQUA, 'o', 'joint'), JC: (VIOLET, 's', 'joint + checkpoints')}
    labels = ['half rate', 'eval rate', 'double rate', 'short-heavy\nmix', 'long-heavy\nmix']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
    for ax, name in zip(axes, ('M4', 'T4')):
        policies = list(data[name])
        width = 0.22
        ax.axhline(1, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
        for index, policy in enumerate(policies):
            color, marker, label = look[policy]
            offset = (index - (len(policies) - 1) / 2) * width
            means = []
            for position, cond in enumerate(CONDITIONS):
                values = list(data[name][policy][cond].values())
                ax.scatter([position + offset] * len(values), values, s=13, color=color, marker=marker, alpha=0.45, linewidth=0, zorder=2)
                means.append(statistics.geometric_mean(values) if values else float('nan'))
            ax.scatter([p + offset for p in range(len(CONDITIONS))], means, s=34, color=color, marker=marker, edgecolor='white',
                       linewidth=0.8, zorder=3, label=label)
        ax.set_yscale('log')
        ax.set_yticks([0.15, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.15', '0.25', '0.5', '0.75', '1'])
        ax.minorticks_off()
        ax.set_ylim(0.13, 1.25)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(CONDITIONS) - 0.5)
        ax.grid(axis='x', visible=False)
        ax.set_title(f"({'a' if name == 'M4' else 'b'}) {name}")
        ax.text(len(CONDITIONS) - 0.52, 1.03, 'FIFO', fontsize=7, color=INK2, ha='right', va='bottom')
    axes[0].set_ylabel('Mean job completion time\nrelative to FIFO (log scale)')
    handles, names = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, names, loc='lower left', frameon=False, handletextpad=0.3, borderaxespad=0.6)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(FIG / 'p2_load.pdf')
    plt.close(fig)


def figure_waits() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.05), sharey=True)
    for ax, platform in zip(axes, (M4, T4)):
        name = platform['name']
        pairs = paired(platform['main'] + '/sensitivity', 'paired_t0.csv')
        frame = runs(platform['main'] + '/sensitivity')
        adaptive = JOINT if name == 'M4' else CACHE
        policies = [(TTL, BLUE, 's', 'Fixed TTL'),
                    (adaptive, AQUA, 'o', 'Joint' if name == 'M4' else 'Cost lease')]
        if name == 'M4':
            policies.insert(0, (B2F, ORANGE, 'D', 'Cap + affinity'))
        ax.axhline(1, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
        for index, (policy, color, marker, label) in enumerate(policies):
            for position, gap in enumerate(('recorded', 'fixed:15')):
                row = ratio(pairs, policy, FIFO, gap_mode=gap)
                if row is None:
                    raise ValueError(f'Missing paired tool-wait result: {name}, {policy}, {gap}')
                offset = (index - (len(policies) - 1) / 2) * 0.18
                x = position + offset
                value = row['jct_ratio']
                ax.errorbar(x, value, yerr=[[value - row['jct_ratio_ci_low']],
                                          [row['jct_ratio_ci_high'] - value]],
                            color=color, marker=marker, markersize=5, capsize=2,
                            linewidth=1, label=label if position == 0 else None, zorder=3)
                cell = frame[(frame['policy_label'] == policy) & (frame['gap_mode'] == gap)]
                fifo = frame[(frame['policy_label'] == FIFO) & (frame['gap_mode'] == gap)]
                ratios = (cell.set_index('seed')['jct_mean_s'] / fifo.set_index('seed')['jct_mean_s']).dropna()
                ax.scatter([x] * len(ratios), ratios, marker=marker, s=10, color=color, alpha=0.35, zorder=2)
        ax.set_title(f"({'a' if name == 'M4' else 'b'}) {name}")
        ax.set_xticks([0, 1], ['Recorded waits\n(median 0.96 s)', 'Fixed 15 s waits'])
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylim(0.15, 1.62)
        ax.grid(axis='x', visible=False)
        ax.legend(loc='upper left', frameon=False, fontsize=7, handletextpad=0.3)
        ax.text(1.38, 1.02, 'FIFO', ha='right', va='bottom', fontsize=7, color=INK2)
    axes[0].set_ylabel('Mean JCT relative to FIFO\n(lower is faster)')
    fig.tight_layout(pad=0.4, w_pad=1)
    fig.savefig(FIG / 'p2_waits.pdf')
    plt.close(fig)


def figure_design() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.85))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis('off')

    def box(x, y, w, h, text, color=INK2, fill='white'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.4',
                                       linewidth=0.8, edgecolor=color, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.8, linespacing=1.2)

    def arrow(start, end, color=INK2):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=7,
                                        linewidth=0.8, color=color))

    box(1, 84, 98, 14, 'Agent tasks: model call, tool wait, longer prompt', fill='#f4f4f4')
    arrow((25, 84), (25, 75))
    arrow((75, 84), (75, 75))
    ax.text(27, 79, 'new tasks', fontsize=6.3, va='center')
    ax.text(77, 79, 'tool returns', fontsize=6.3, va='center')
    box(1, 30, 98, 44, '', fill='white')
    ax.text(4, 70, 'Cost-aware scheduler', fontsize=7, fontweight='bold', va='center')
    box(4, 49, 44, 15, 'Affinity + continuation-first\nqueue, with aging', BLUE, '#e9f2fd')
    box(52, 49, 44, 15, 'Online costs: prefill,\nsave, restore, tool waits', VIOLET, '#eeeafc')
    box(4, 33, 92, 12, 'Slot ownership + lease: keep / save / evict', AQUA, '#e6f8f4')
    arrow((24, 30), (24, 15))
    arrow((79, 30), (79, 15))
    ax.text(26, 23, 'id_slot', fontsize=6.3, va='center')
    ax.text(81, 23, 'save / restore', fontsize=6.3, va='center')
    box(1, 1, 57, 13, 'llama-server, two KV slots\n12,288 tokens per slot', fill='#f4f4f4')
    box(65, 1, 34, 13, 'SSD checkpoints\n4 GiB quota', fill='#f4f4f4')
    arrow((45, 15), (45, 29), VIOLET)
    ax.text(47, 23, 'timings', fontsize=6.3, va='center', color=VIOLET)
    fig.tight_layout(pad=0.1)
    fig.savefig(FIG / 'p2_design.pdf')
    plt.close(fig)


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    counts()
    costs()
    mechanisms()
    dev_table()
    eval_table()
    for platform in (M4, T4):
        frame = runs(platform['main'] + '/eval')
        table = seed_mean(frame[frame['trial'] == 0], ['mean_ready_wait_s'])
        note(f"Mean ready-queue wait per request, {platform['name']} (trial 0)", '; '.join(
            f"{policy}: {table.loc[policy, 'mean_ready_wait_s']:.3f} s" for policy in (FIFO, JC)))
    points = frontier()
    data = load()
    gaps()
    figure_design()
    figure_frontier(points)
    figure_load(data)
    figure_waits()
    header = ['# Numbers quoted in report/phase2.tex', '',
              'Generated by `scripts/phase2/8_final_report.py` from the committed summaries. Paired ratios are',
              'the summarizer\'s own (`paired_*.csv`): trials averaged within a seed, seeds weighted equally,',
              '95% interval from a seed-cluster bootstrap. JCT ratio below 1 favors the first policy.',
              'P50 and P95 JCT columns average per-run quantiles; long-task contention delay is a per-run P95.', '']
    (ROOT / 'report' / 'phase2_numbers.md').write_text('\n'.join(header + NOTES) + '\n')
    print(f'wrote {len(NOTES)} notes, 6 tables and 4 figures')


if __name__ == '__main__':
    main()
