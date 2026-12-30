"""Evaluate a trained TokenCom-GQ checkpoint at one or more SNRs."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import run_classification as r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=r.TOKENCOM / "data")
    parser.add_argument("--snr", type=float, nargs="+", default=[3, 6, 9, 12, 15])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=100042)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.method = "tokencom"
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not r.matches_checkpoint_method(args.method, ck):
        parser.error("Expected a TokenCom-GQ checkpoint")
    config = ck["config"]
    model = r.build_model(args.method, config["snr"], config["architecture"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    transform = r.transforms.Compose([
        r.transforms.ToTensor(),
        r.transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010)),
    ])
    dataset = r.datasets.CIFAR10(args.data_root, train=False, transform=transform, download=False)
    rows = []
    for snr in args.snr:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model.snr = float(snr)
        loader = r.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        metrics = r.evaluate(args, model, loader, device, r.QAM(16, snr), ck["epoch"])
        row = dict(snr_db=snr, train_snr_db=config["snr"], checkpoint_epoch=ck["epoch"],
                   test_examples=len(dataset), test_seed=args.seed, **metrics)
        print(json.dumps(row), flush=True)
        rows.append(row)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        with (args.output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["snr_db", "test_accuracy", "test_ce",
                                    "qam_symbol_error_rate", "checkpoint_epoch"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
