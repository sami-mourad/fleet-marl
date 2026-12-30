"""Rebuild the pinned POGEMA QMIX metadata from an independently obtained PDF."""

import argparse
import hashlib
import json
import re
from pathlib import Path

PDF_SHA = "eb871bc2a41fce87594ff8027dadc26c1d4b4f8251a4bd9d027569a8551d56ce"


def parse(pages):
    h, env, cost = (" ".join(p.split()) for p in pages)
    table = re.search(
        r"Hyperparameter IQL QPLEX QMIX VDN Batch Size \d+ \d+ (\d+) \d+ "
        r"Learning Rate [\d.]+ [\d.]+ ([\d.]+) [\d.]+ RNN Size \d+ \d+ (\d+) \d+ Table 9:",
        h,
    )
    board = re.search(r"approximately (\d+) × (\d+).*?with (\d+) agents", env)
    budget = re.search(r"for (\d+) million environment steps.*?average of (\d+) GPU hours", cost)
    if (
        not (table and board and budget)
        or "PyMARL2" not in h
        or any(field not in env for field in ["Follower", "vectorized observation", "Mazes"])
    ):
        raise ValueError("unexpected Table 9 or training context")
    return {
        "reference": "https://arxiv.org/pdf/2407.14931v3#page=27",
        "pdf_sha256": PDF_SHA,
        "pages": [27, 28, 29],
        "table": 9,
        "algorithm": "QMIX",
        "framework": "PyMARL2",
        "batch": int(table[1]),
        "learning_rate": float(table[2]),
        "rnn": int(table[3]),
        "approx_map": [int(board[1]), int(board[2])],
        "agents": int(board[3]),
        "generator": "Mazes",
        "input": "Follower preprocessing, vectorized",
        "environment_steps": int(budget[1]) * 10**6,
        "reported_mean_gpu_hours_per_algorithm": int(budget[2]),
        "unresolved": [
            "exact code revision",
            "replay settings",
            "decay schedule",
            "seed list",
            "complete wrapper configuration",
            "device occupancy",
            "power trace",
        ],
    }


def extract(pdf):
    from pypdf import PdfReader

    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA:
        raise ValueError("expected the pinned April 2025 PDF, check for a revision")
    reader = PdfReader(pdf)
    return parse(reader.pages[i].extract_text() for i in (26, 27, 28))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    print(json.dumps(extract(p.parse_args().pdf), sort_keys=True, indent=2))
