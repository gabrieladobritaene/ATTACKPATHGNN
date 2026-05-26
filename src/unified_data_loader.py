"""
Unified Data Loader for Smart Contract Vulnerability Detection
Loads both malicious (CSV) and benign (Parquet) samples
"""

import os
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import ast
from tqdm import tqdm
import torch
from torch_geometric.data import HeteroData
from sklearn.model_selection import train_test_split
import numpy as np


def load_malicious_from_csv(csv_path: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load malicious contracts from CSV file"""
    print(f"Loading malicious contracts from: {csv_path}")

    df = pd.read_csv(csv_path, nrows=max_samples)
    df_filtered = df[df['nb_vulnerabilities'] > 0].copy()
    df_filtered['label'] = 1
    df_filtered['source'] = 'malicious_csv'

    print(f"Loaded {len(df_filtered)} malicious samples (filtered from {len(df)})")
    print(f"   Average vulnerabilities: {df_filtered['nb_vulnerabilities'].mean():.2f}")

    return df_filtered


def load_benign_from_parquet(parquet_dir: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load benign contracts from parquet files"""
    print(f"Loading benign contracts from: {parquet_dir}")

    parquet_files = list(Path(parquet_dir).glob("*.parquet"))
    print(f"Found {len(parquet_files)} parquet files")

    all_benign = []
    total_loaded = 0

    for pf in parquet_files:
        if max_samples and total_loaded >= max_samples:
            break

        df_part = pd.read_parquet(pf)

        remaining = max_samples - total_loaded if max_samples else len(df_part)
        samples_to_take = min(len(df_part), remaining)

        if samples_to_take < len(df_part):
            df_part = df_part.sample(n=samples_to_take, random_state=42)

        # Detect address column name
        addr_col = None
        for candidate in ['contract_address', 'address', 'addr', 'contract_addr']:
            if candidate in df_part.columns:
                addr_col = candidate
                break

        if addr_col is None:
            df_part['address'] = [f'benign_{pf.stem}_{i}' for i in range(len(df_part))]
        elif addr_col != 'address':
            df_part.rename(columns={addr_col: 'address'}, inplace=True)

        # Detect source code column name
        code_col = None
        for candidate in ['source_code', 'code', 'src', 'contract_source', 'source']:
            if candidate in df_part.columns:
                code_col = candidate
                break

        if code_col is None:
            print(f"   WARNING: No source code column found in {pf.name}, columns: {df_part.columns.tolist()}")
            continue
        elif code_col != 'source_code':
            df_part.rename(columns={code_col: 'source_code'}, inplace=True)

        df_part = df_part[['address', 'source_code']].copy()
        df_part['label'] = 0
        df_part['nb_vulnerabilities'] = 0
        df_part['tools'] = '{}'
        df_part['source'] = f'benign_{pf.name}'

        all_benign.append(df_part)
        total_loaded += len(df_part)

        print(f"   Loaded {len(df_part)} samples from {pf.name}")

    if not all_benign:
        print("WARNING: No benign samples loaded!")
        return pd.DataFrame(columns=['address', 'source_code', 'label', 'nb_vulnerabilities', 'tools', 'source'])

    df_benign = pd.concat(all_benign, ignore_index=True)
    print(f"Total benign samples loaded: {len(df_benign)}")

    return df_benign


def merge_datasets(df_malicious: pd.DataFrame, df_benign: pd.DataFrame,
                   balance_ratio: float = 1.0) -> pd.DataFrame:
    print(f"\nMerging datasets...")
    print(f"   Malicious samples: {len(df_malicious)}")
    print(f"   Benign samples: {len(df_benign)}")

    if balance_ratio > 0:
        n_malicious = len(df_malicious)
        n_benign_target = int(n_malicious * balance_ratio)

        if n_benign_target < len(df_benign):
            df_benign = df_benign.sample(n=n_benign_target, random_state=42)
            print(f"   Sampled {n_benign_target} benign samples for balance")
        elif n_benign_target > len(df_benign):
            print(f"   Not enough benign samples for perfect balance")

    df_combined = pd.concat([df_malicious, df_benign], ignore_index=True)
    df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Combined dataset: {len(df_combined)} samples")
    print(f"   Label distribution: {df_combined['label'].value_counts().to_dict()}")

    return df_combined


def _build_one(args):
    """Build a single graph -- used by both serial and parallel paths."""
    builder, code, label, tools_str, address, source, idx = args
    if not isinstance(code, str) or len(code) < 50:
        return None
    vulnerabilities = {}
    if label == 1 and tools_str:
        try:
            tools_data = ast.literal_eval(tools_str)
            for tool, data in tools_data.items():
                if 'vulnerabilities' in data:
                    vulnerabilities[tool] = data['vulnerabilities']
        except Exception:
            pass
    try:
        graph = builder.build(code, label=label, vulnerabilities=vulnerabilities)
        graph.address = address
        graph.source = source
        graph.row_idx = idx
        return graph
    except Exception:
        return None


def build_graphs_from_dataframe(df: pd.DataFrame, builder, max_samples: Optional[int] = None) -> List[HeteroData]:
    from concurrent.futures import ThreadPoolExecutor
    import time as _time

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    print(f"\nBuilding graphs from {len(df)} samples...")

    tasks = []
    for idx, row in df.iterrows():
        code = row['source_code']
        if pd.isna(code):
            continue
        tools_str = row.get('tools', None)
        if pd.isna(tools_str):
            tools_str = None
        tasks.append((
            builder, code, row['label'], tools_str,
            row['address'], row['source'], idx,
        ))

    graphs = []
    t0 = _time.perf_counter()

    for task in tqdm(tasks, desc="Building graphs"):
        g = _build_one(task)
        if g is not None:
            graphs.append(g)

    elapsed = _time.perf_counter() - t0
    print(f"Built {len(graphs)} graphs in {elapsed:.1f}s ({elapsed/max(len(graphs),1):.2f}s/graph)")

    if graphs:
        labels = [g.y.item() for g in graphs]
        unique, counts = np.unique(labels, return_counts=True)
        print(f"Graph label distribution:")
        for label, count in zip(unique, counts):
            print(f"   Label {int(label)}: {count} samples ({count / len(graphs) * 100:.1f}%)")

    return graphs


def load_unified_dataset(malicious_csv: str,
                         benign_parquet_dir: str,
                         builder,
                         max_malicious: Optional[int] = None,
                         max_benign: Optional[int] = None,
                         balance_ratio: float = 1.0) -> Tuple[List[HeteroData], pd.DataFrame]:
    print("Loading Unified Dataset")
    print("=" * 60)

    df_malicious = load_malicious_from_csv(malicious_csv, max_malicious)
    df_benign = load_benign_from_parquet(benign_parquet_dir, max_benign)
    df_combined = merge_datasets(df_malicious, df_benign, balance_ratio)
    graphs = build_graphs_from_dataframe(df_combined, builder)

    return graphs, df_combined


def create_data_splits(graphs: List[HeteroData],
                       test_size: float = 0.2,
                       val_size: float = 0.1,
                       stratify: bool = True) -> Tuple[List[HeteroData], List[HeteroData], List[HeteroData]]:
    print(f"\nCreating data splits...")

    labels = [g.y.item() for g in graphs]

    if stratify:
        train_val_graphs, test_graphs = train_test_split(
            graphs, test_size=test_size, random_state=42, stratify=labels
        )
    else:
        train_val_graphs, test_graphs = train_test_split(
            graphs, test_size=test_size, random_state=42
        )

    train_val_labels = [g.y.item() for g in train_val_graphs]
    val_proportion = val_size / (1 - test_size)

    if stratify:
        train_graphs, val_graphs = train_test_split(
            train_val_graphs, test_size=val_proportion, random_state=42, stratify=train_val_labels
        )
    else:
        train_graphs, val_graphs = train_test_split(
            train_val_graphs, test_size=val_proportion, random_state=42
        )

    def print_split_stats(split_name, split_graphs):
        split_labels = [g.y.item() for g in split_graphs]
        unique, counts = np.unique(split_labels, return_counts=True)
        print(f"\n{split_name} set: {len(split_graphs)} samples")
        for label, count in zip(unique, counts):
            print(f"   Label {int(label)}: {count} ({count / len(split_graphs) * 100:.1f}%)")

    print_split_stats("Training", train_graphs)
    print_split_stats("Validation", val_graphs)
    print_split_stats("Test", test_graphs)

    return train_graphs, val_graphs, test_graphs


def load_data_for_training(malicious_csv: str,
                           benign_parquet_dir: str,
                           builder,
                           max_samples_per_class: int = 5000,
                           balance_ratio: float = 1.0) -> Tuple:
    graphs, df_combined = load_unified_dataset(
        malicious_csv=malicious_csv,
        benign_parquet_dir=benign_parquet_dir,
        builder=builder,
        max_malicious=max_samples_per_class,
        max_benign=max_samples_per_class,
        balance_ratio=balance_ratio
    )

    train_graphs, val_graphs, test_graphs = create_data_splits(
        graphs,
        test_size=0.2,
        val_size=0.1,
        stratify=True
    )

    return train_graphs, val_graphs, test_graphs, df_combined
