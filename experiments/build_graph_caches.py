"""Build the graph-diagram caches of one atomic filtration of a dataset's filtration pool, under the
current code tag (utils.persistence.GRAPH_DIAGRAM_TAG), before the analysis tasks read them.

The analysis scripts (analyze_gamma_filt.py, exp_outer_test_selected_filt.py, cert_firing_valid_fps.py)
build the caches lazily through grid_common.build_graph_diagrams; run as 50 parallel cluster tasks per
dataset they would all compute the same files at once. This script builds them one (dataset, atomic
filtration) per task, with the same dims and mode as build_graph_diagrams (union_h0=True; the
pipeline's extended=True is overridden by union_h0 in graph_to_persistence).

    python experiments/build_graph_caches.py --dataset COX2 --list        # atomic filtrations, one per line
    python experiments/build_graph_caches.py --dataset COX2 --index 3     # build the 4th (0-based)
    python experiments/build_graph_caches.py --dataset COX2 --all         # build all, sequentially
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.datasets import load_dataset
from utils.persistence import graphs_to_persistence_cached, GRAPH_DIAGRAM_TAG
from experiments.analyze_gamma_filt import _POOL_MODULE


def atomic(ds):
    need = {}
    for cfg in _POOL_MODULE[ds].POOL:
        for f in cfg['filts']:
            need.setdefault(f, set()).update(cfg['dims'])
    return sorted((f, sorted(d)) for f, d in need.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--list', action='store_true')
    g.add_argument('--index', type=int)
    g.add_argument('--all', action='store_true')
    a = ap.parse_args()
    todo = atomic(a.dataset)
    if a.list:
        for f, d in todo:
            print(f, d)
        return
    if a.index is not None:
        if a.index >= len(todo):
            print(f'{a.dataset}: index {a.index} >= {len(todo)} atomic filtrations, nothing to do')
            return
        todo = [todo[a.index]]
    graphs, _ = load_dataset(a.dataset)
    for f, d in todo:
        t0 = time.time()
        graphs_to_persistence_cached(graphs, dataset_name=a.dataset, filtration=f, dims=d,
                                     union_h0=True)
        print(f'{a.dataset} {f} dims={d} tag={GRAPH_DIAGRAM_TAG}: {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
