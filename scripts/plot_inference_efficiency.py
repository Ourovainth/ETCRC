"""Draw the two-panel E6 figure from verified standalone E6 requests, or an explicit empty draft."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from runner.paper_latency import (DATASETS, METHODS, PROTOCOL, COUNTS, REPEATS, SEEDS, SELECTION_SEED,
                                  aggregate, panel_ids)
from runner.paper_store import json_rows, read

COLORS = dict(Vanilla='#647489', ETCRC='#007D76')
NAMES = ('AIME 2024 (n=30)', 'AMC 2023 (n=40)')


def load_report(folder):
    """Reject partial tables, stale scatter points and accidental mixing of campaigns."""
    status = read(folder/'summary.json')
    if (status.get('protocol') != PROTOCOL or status['missing']
            or status.get('repeat_ids') != list(REPEATS) or status.get('engine_seeds') != list(SEEDS)
            or status.get('selection_seed') != SELECTION_SEED
            or not status['release_digest'] or not status['campaign']):
        raise ValueError('Expected a complete standalone E6 report. Run paper.py e6 to verify it.')
    panel = panel_ids()
    if {d: len(panel[d]) for d in DATASETS} != COUNTS:
        raise ValueError('Expected the fixed 30 AIME24 and 40 AMC23 questions')
    means, paired = aggregate(json_rows(folder/'requests.jsonl'), panel)
    if (means != status['complete'] or means != read(folder/'means.json') or
            paired != json_rows(folder/'paired_speedups.jsonl')):
        raise ValueError('E6 plot inputs disagree. Rebuild the report first.')
    return means, paired


def plot(output, means, paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': .7, 'axes.edgecolor': '#454C56',
                         'axes.labelcolor': '#182533', 'text.color': '#182533',
                         'xtick.color': '#283A46', 'ytick.color': '#283A46',
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.65, 2.28), gridspec_kw={'width_ratios': [1.17, 1]})
    fig.subplots_adjust(left=.086, right=.976, top=.815, bottom=.325, wspace=.41)
    for ax in (left, right):
        ax.spines[['right', 'top']].set_visible(False)
        ax.tick_params(length=2.2, width=.6, pad=3)
        ax.set_axisbelow(True)
    labels = [Patch(color=COLORS[m], label=m) for m in METHODS]
    left.legend(handles=labels, loc='lower center', bbox_to_anchor=(.5, 1.035), ncol=2, frameon=False,
                handlelength=1, handleheight=.72, columnspacing=1.2, handletextpad=.42,
                fontsize=8.2, borderaxespad=0)
    left.set_ylabel('Mean latency (s)')
    left.set_xlim(-.55, 1.55)
    left.set_xticks([0, 1], NAMES)
    offsets = [-.125, .125]
    if means:
        by_cell = {(r['method'], r['dataset']): r['mean_seconds'] for r in means}
        left.set_ylim(0, max(by_cell.values())*1.21)
        left.yaxis.set_major_locator(MaxNLocator(nbins=4))
        left.grid(axis='y', color='#E3E7EA', linewidth=.5)
        for m, off in zip(METHODS, offsets):
            values = [by_cell[m, d] for d in DATASETS]
            bars = left.bar([off, 1+off], values, width=.218, color=COLORS[m])
            left.bar_label(bars, labels=[f'{x:.3g}' for x in values], padding=2, fontsize=7.4)
    else:
        left.set_yticks([])
        for m, off in zip(METHODS, offsets):
            for x in (off, 1+off):
                left.text(x, .42, '–', color=COLORS[m], fontsize=16, weight='bold',
                          ha='center', va='center', transform=left.get_xaxis_transform())
    markers = {'ETCRC': 'o'}
    legend = [Line2D([], [], ls='', marker=markers[m], color=COLORS[m], markersize=4.7,
                     label=m) for m in METHODS[1:]]
    line = dict(color='#737983', linewidth=.9, linestyle=(0, (4, 3)))
    legend.append(Line2D([], [], **line, label=r'$y=x$'))
    right.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, 1.035), ncol=2, frameon=False,
                 handlelength=1.45, columnspacing=1, handletextpad=.35, fontsize=8.2, borderaxespad=0)
    right.set_xlabel('Token speedup (×)', labelpad=2.6)
    right.set_ylabel('Time speedup (×)')
    if paired:
        for m in METHODS[1:]:
            rows = [p for p in paired if p['method'] == m]
            right.scatter([p['token_speedup'] for p in rows], [p['time_speedup'] for p in rows],
                          color=COLORS[m], marker=markers[m], s=7.5, alpha=.54, edgecolors='none', zorder=2)
        xmax, ymax = [max(1., max(r[key] for r in paired))*1.055
                      for key in ('token_speedup', 'time_speedup')]
        right.xaxis.set_major_locator(MaxNLocator(nbins=5))
        right.yaxis.set_major_locator(MaxNLocator(nbins=4))
        right.grid(color='#E3E7EA', linewidth=.5)
    else:
        xmax = ymax = 1
        right.set_xticks([])
        right.set_yticks([])
    end = min(xmax, ymax)
    right.plot([0, end], [0, end], **line, zorder=1)
    right.set(xlim=(0, xmax), ylim=(0, ymax))
    for ax, title in zip((left, right), ('(a) Generation latency', '(b) Speedups on AIME 2024')):
        pos = ax.get_position()
        fig.text((pos.x0+pos.x1)/2, .026, title, ha='center', va='bottom', weight='bold', fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--report', type=Path, help='Campaign reports/E6/standalone directory')
    mode.add_argument('--placeholder', action='store_true', help='Empty axes and dashes for a draft')
    parser.add_argument('--output', type=Path, default=Path('etcrc-efficiency.pdf'))
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != '.pdf':
        parser.error('Choose a vector .pdf output')
    data = ([], []) if args.placeholder else load_report(args.report)
    plot(args.output, *data)


if __name__ == '__main__':
    main()
