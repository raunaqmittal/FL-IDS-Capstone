# data_loader.py — downloads a dataset from Kaggle and writes ONE raw parquet file:
# feature columns (numbers or short text) plus a text "Label" column.
# Identifier columns (IPs, ports, timestamps, free text) are dropped here because
# they let a model memorise the testbed instead of learning attack behaviour.

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.configs.paths import RAW_DIR

TON_IOT_KAGGLE = "fadiabuzwayed/ton-iot-train-test-network"
TON_IOT_DROP = [
    "ts", "src_ip", "dst_ip", "src_port", "dst_port",                       # identifiers
    "dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent",  # free text
    "label",                                                                # binary copy of "type"
]

# NF-ToN-IoT-v2 is downloaded by hand from the University of Queensland:
# https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5
NF_TON_IOT_CSV = RAW_DIR / "TON IoT" / "data" / "NF-ToN-IoT-v2.csv"
NF_TON_IOT_DROP = [
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",   # identifiers
    "DNS_QUERY_ID",                                                   # random transaction number
    "Label",                                                          # binary copy of "Attack"
]

CICIOT2023_KAGGLE = "madhavmalhotra/unb-cic-iot-dataset"


def _download(kaggle_name: str) -> Path:
    import kagglehub
    path = Path(kagglehub.dataset_download(kaggle_name))
    logging.info(f"Dataset {kaggle_name} available at {path}")
    return path


def write_ton_iot(raw_path: Path) -> None:
    """TON_IoT network subset: 461,043 rows, 10 classes."""
    try:
        csv = next(_download(TON_IOT_KAGGLE).rglob("*.csv"))
        df = pd.read_csv(csv, low_memory=False)
        df = df.drop(columns=TON_IOT_DROP).rename(columns={"type": "Label"})
        df.to_parquet(raw_path, index=False)
        logging.info(f"TON_IoT raw parquet saved: {len(df):,} rows → {raw_path}")
    except Exception as e:
        raise FLIDSException(e, sys)


def write_nf_ton_iot_v2(raw_path: Path, csv: Path = NF_TON_IOT_CSV) -> None:
    """NF-ToN-IoT-v2: about 16.9M NetFlow records, 10 classes. Written in chunks to save memory."""
    try:
        writer, rows = None, 0
        for df in pd.read_csv(csv, chunksize=1_000_000):
            df = df.drop(columns=NF_TON_IOT_DROP).rename(columns={"Attack": "Label"})
            features = [c for c in df.columns if c != "Label"]
            df[features] = df[features].astype("float32")
            table = pa.Table.from_pandas(df, preserve_index=False)
            writer = writer or pq.ParquetWriter(raw_path, table.schema)
            writer.write_table(table)
            rows += len(df)
        writer.close()
        logging.info(f"NF-ToN-IoT-v2 raw parquet saved: {rows:,} rows → {raw_path}")
    except Exception as e:
        raise FLIDSException(e, sys)


def ciciot2023_family(label: str) -> str:
    """Map the 34 fine CICIoT2023 labels to the 8 families used in the paper."""
    if label == "BenignTraffic":
        return "Benign"
    for family in ("DDoS", "DoS", "Mirai", "Recon"):
        if label.startswith(family):
            return family
    if label == "VulnerabilityScan":
        return "Recon"
    if "Spoofing" in label:
        return "Spoofing"
    if label == "DictionaryBruteForce":
        return "BruteForce"
    return "Web"


def write_ciciot2023(raw_path: Path) -> None:
    """CICIoT2023: about 46.7M rows in many CSV files, so it is written file by file."""
    try:
        files = sorted(_download(CICIOT2023_KAGGLE).rglob("*.csv"))
        writer, rows = None, 0
        for csv in files:
            df = pd.read_csv(csv)
            df["Label"] = df.pop("label").map(ciciot2023_family)
            features = [c for c in df.columns if c != "Label"]
            df[features] = df[features].astype("float32")
            table = pa.Table.from_pandas(df, preserve_index=False)
            writer = writer or pq.ParquetWriter(raw_path, table.schema)
            writer.write_table(table)
            rows += len(df)
        writer.close()
        logging.info(f"CICIoT2023 raw parquet saved: {rows:,} rows from {len(files)} files → {raw_path}")
    except Exception as e:
        raise FLIDSException(e, sys)


WRITERS = {"nf_ton_iot_v2": write_nf_ton_iot_v2, "ton_iot": write_ton_iot, "ciciot2023": write_ciciot2023}
