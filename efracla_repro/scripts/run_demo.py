from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.synthetic import generate_synthetic_dynamic_graph
from src.train import TrainConfig, train_efracla


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--out', type=str, default='results/demo_metrics.json')
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))

    windows = generate_synthetic_dynamic_graph(**cfg['data'])
    tcfg = TrainConfig(**cfg['train'])

    metrics = train_efracla(windows, tcfg)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('Demo finished. Metrics:')
    print(json.dumps(metrics, indent=2))
    print(f'Written to {out_path}')


if __name__ == '__main__':
    main()
