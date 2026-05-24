"""
CNN data preparation for wick-only order-block retest recognition.

The CNN is trained on chart windows ending exactly at the first candle that
retouches the confirmed order block. A valid retest is a wick-only touch:
the wick reaches the OB zone while the candle body remains outside it.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# Add repository root to path for package-style imports when launched as a file.
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from mt5_integration.cnn.chart_generator import ChartImageGenerator


logger = logging.getLogger(__name__)

LABELS = ("VALID", "NEUTRAL", "INVALID")


@dataclass
class Candle:
    """Minimal OHLC candle used by the offline data pipeline."""

    time: int
    open: float
    high: float
    low: float
    close: float


@dataclass
class OrderBlock:
    """Order block detected from a reference candle and an impulse gap."""

    index: int
    type: str
    zone_high: float
    zone_low: float
    reference_candle_index: int
    quality_score: int
    formed_time: int
    imbalance_size: float
    imbalance_ratio: float


@dataclass
class RetestEntryAnnotation:
    """Annotation metadata for the CNN training target."""

    label: str
    reason: str
    decision_index: int
    retest_index: Optional[int]
    candles_to_retest: Optional[int]
    touch_type: str
    wick_only: bool
    touches_zone: bool
    body_overlaps_zone: bool
    close_inside_zone: bool
    open_inside_zone: bool
    body_low: Optional[float]
    body_high: Optional[float]
    wick_extreme: Optional[float]
    zone_boundary_touched: Optional[float]


class RetestEntryAnnotator:
    """Label order blocks from the first wick-only retest candle."""

    def __init__(
        self,
        retest_lookforward_candles: int = 96,
        price_tolerance: float = 1e-9,
    ):
        self.retest_lookforward_candles = retest_lookforward_candles
        self.price_tolerance = price_tolerance

    def annotate_order_block(
        self,
        candles: List[Candle],
        ob: OrderBlock,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Label an order block using the first candle that retouches the zone.

        VALID means the first retouch is made by wick only: for a bullish OB,
        the lower wick touches the zone while the candle body remains above it;
        for a bearish OB, the upper wick touches the zone while the body remains
        below it. A candle whose body or close is inside the OB is INVALID.
        NEUTRAL means no retouch was found in the configured search window.
        """

        retest_search_end = self._search_end(len(candles), ob.index)
        for index in range(ob.index + 1, retest_search_end):
            candle = candles[index]
            touch = self._classify_touch(ob, candle)
            if not touch["touches_zone"]:
                continue

            if touch["wick_only"]:
                annotation = RetestEntryAnnotation(
                    label="VALID",
                    reason="wick_only_retest",
                    decision_index=index,
                    retest_index=index,
                    candles_to_retest=index - ob.index,
                    **touch,
                )
            else:
                annotation = RetestEntryAnnotation(
                    label="INVALID",
                    reason="body_or_close_inside_zone",
                    decision_index=index,
                    retest_index=index,
                    candles_to_retest=index - ob.index,
                    **touch,
                )
            return annotation.label, asdict(annotation)

        annotation = RetestEntryAnnotation(
            label="NEUTRAL",
            reason="no_retest",
            decision_index=max(ob.index, retest_search_end - 1),
            retest_index=None,
            candles_to_retest=None,
            touch_type="none",
            wick_only=False,
            touches_zone=False,
            body_overlaps_zone=False,
            close_inside_zone=False,
            open_inside_zone=False,
            body_low=None,
            body_high=None,
            wick_extreme=None,
            zone_boundary_touched=None,
        )
        return annotation.label, asdict(annotation)

    def _search_end(self, candles_count: int, ob_index: int) -> int:
        if self.retest_lookforward_candles <= 0:
            return candles_count
        return min(ob_index + 1 + self.retest_lookforward_candles, candles_count)

    def _classify_touch(self, ob: OrderBlock, candle: Candle) -> Dict[str, Any]:
        tol = self.price_tolerance
        body_low = min(candle.open, candle.close)
        body_high = max(candle.open, candle.close)
        touches_zone = candle.high >= ob.zone_low - tol and candle.low <= ob.zone_high + tol
        body_overlaps_zone = body_high >= ob.zone_low - tol and body_low <= ob.zone_high + tol
        close_inside_zone = ob.zone_low - tol <= candle.close <= ob.zone_high + tol
        open_inside_zone = ob.zone_low - tol <= candle.open <= ob.zone_high + tol

        if ob.type == "bullish":
            wick_only = touches_zone and candle.low <= ob.zone_high + tol and body_low > ob.zone_high + tol
            wick_extreme = candle.low
            zone_boundary = ob.zone_high
            touch_type = "lower_wick" if wick_only else ("body_touch" if touches_zone else "none")
        else:
            wick_only = touches_zone and candle.high >= ob.zone_low - tol and body_high < ob.zone_low - tol
            wick_extreme = candle.high
            zone_boundary = ob.zone_low
            touch_type = "upper_wick" if wick_only else ("body_touch" if touches_zone else "none")

        return {
            "touch_type": touch_type,
            "wick_only": bool(wick_only),
            "touches_zone": bool(touches_zone),
            "body_overlaps_zone": bool(body_overlaps_zone),
            "close_inside_zone": bool(close_inside_zone),
            "open_inside_zone": bool(open_inside_zone),
            "body_low": body_low,
            "body_high": body_high,
            "wick_extreme": wick_extreme,
            "zone_boundary_touched": zone_boundary,
        }


class OrderBlockDetector:
    """Order block detector aligned with the historical core implementation."""

    def __init__(
        self,
        min_imbalance_ratio: float = 0.5,
        require_impulse2_direction: bool = False,
    ):
        self.min_imbalance_ratio = min_imbalance_ratio
        self.require_impulse2_direction = require_impulse2_direction

    def detect_order_blocks(self, candles: List[Candle]) -> List[OrderBlock]:
        """Detect 3-candle order blocks using the impulse-2 gap."""
        order_blocks: List[OrderBlock] = []
        if len(candles) < 3:
            return order_blocks

        for index in range(len(candles) - 2):
            ref = candles[index]
            imp1 = candles[index + 1]
            imp2 = candles[index + 2]

            bullish = self._is_bullish_ob(ref, imp1, imp2)
            bearish = False if bullish else self._is_bearish_ob(ref, imp1, imp2)
            if not bullish and not bearish:
                continue

            zone_size = ref.high - ref.low
            if zone_size <= 0:
                continue

            if bullish:
                imbalance_size = imp2.low - ref.high
                ob_type = "bullish"
            else:
                imbalance_size = ref.low - imp2.high
                ob_type = "bearish"

            imbalance_ratio = imbalance_size / zone_size
            if imbalance_size <= 0 or imbalance_ratio < self.min_imbalance_ratio:
                continue

            order_blocks.append(
                OrderBlock(
                    index=index + 2,
                    type=ob_type,
                    zone_high=ref.high,
                    zone_low=ref.low,
                    reference_candle_index=index,
                    quality_score=0,
                    formed_time=imp2.time,
                    imbalance_size=imbalance_size,
                    imbalance_ratio=imbalance_ratio,
                )
            )

        logger.info("Detected %s order blocks", len(order_blocks))
        return order_blocks

    def _is_bullish_ob(self, ref: Candle, imp1: Candle, imp2: Candle) -> bool:
        if ref.close >= ref.open:
            return False
        if imp1.close <= imp1.open:
            return False
        if self.require_impulse2_direction and imp2.close <= imp2.open:
            return False
        return imp2.low > ref.high

    def _is_bearish_ob(self, ref: Candle, imp1: Candle, imp2: Candle) -> bool:
        if ref.close <= ref.open:
            return False
        if imp1.close >= imp1.open:
            return False
        if self.require_impulse2_direction and imp2.close >= imp2.open:
            return False
        return imp2.high < ref.low


class CNNDataPreparation:
    """Prepare balanced CNN samples for wick-only retest training."""

    def __init__(
        self,
        data_dir: str = "Final_version_AI_Hackathon-main",
        output_dir: str = "mt5_integration/data",
        input_file: Optional[str] = None,
        image_size: Tuple[int, int] = (224, 224),
        lookback_candles: int = 80,
        retest_lookforward_candles: int = 96,
        min_imbalance_ratio: float = 0.5,
        require_impulse2_direction: bool = False,
        random_seed: int = 42,
        clean_output: bool = True,
        balance_classes: bool = True,
        max_samples_per_label: Optional[int] = None,
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.input_file = Path(input_file) if input_file else None
        self.image_size = image_size
        self.lookback_candles = lookback_candles
        self.retest_lookforward_candles = retest_lookforward_candles
        self.clean_output = clean_output
        self.balance_classes = balance_classes
        self.max_samples_per_label = max_samples_per_label
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

        self.chart_generator = ChartImageGenerator(image_size=image_size)
        self.ob_detector = OrderBlockDetector(
            min_imbalance_ratio=min_imbalance_ratio,
            require_impulse2_direction=require_impulse2_direction,
        )
        self.annotator = RetestEntryAnnotator(
            retest_lookforward_candles=retest_lookforward_candles,
        )

    def resolve_m15_file(self) -> Path:
        """Find the single M15 file used for order-block detection."""
        if self.input_file is not None:
            if not self.input_file.exists():
                raise FileNotFoundError(f"M15 input file not found: {self.input_file}")
            return self.input_file

        candidates: List[Path] = []
        if self.data_dir.is_file():
            candidates.append(self.data_dir)
        elif self.data_dir.exists():
            candidates.extend(self.data_dir.glob("*M15*.xlsx"))
            candidates.extend(self.data_dir.glob("**/*M15*.xlsx"))

        if not candidates:
            candidates.extend(Path(".").glob("*XAUUSD*/*M15*.xlsx"))
            candidates.extend(Path(".").glob("**/*XAUUSD*/*M15*.xlsx"))

        unique_candidates = sorted({candidate.resolve() for candidate in candidates})
        if not unique_candidates:
            raise FileNotFoundError(
                "No M15 Excel file found. Pass --input-file with data_2020_2024_M15.xlsx."
            )
        return unique_candidates[0]

    def load_historical_data(self) -> pd.DataFrame:
        """Load only the M15 historical XAUUSD file."""
        file_path = self.resolve_m15_file()
        logger.info("Loading M15 historical data: %s", file_path)
        df = pd.read_excel(file_path)

        required_columns = ["time", "open", "high", "low", "close"]
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if df["time"].dtype == "object" or "datetime" in str(df["time"].dtype):
            df["time"] = pd.to_datetime(df["time"]).astype("int64") // 10**9

        df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        logger.info(
            "Loaded %s M15 candles from %s to %s",
            len(df),
            pd.to_datetime(df["time"].min(), unit="s"),
            pd.to_datetime(df["time"].max(), unit="s"),
        )
        return df

    @staticmethod
    def df_to_candles(df: pd.DataFrame) -> List[Candle]:
        """Convert a DataFrame to Candle objects."""
        return [
            Candle(
                time=int(row.time),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
            )
            for row in df.itertuples(index=False)
        ]

    def prepare_dataset(self, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict[str, Any]:
        """Prepare, split, save, and return dataset statistics."""
        logger.info("=" * 80)
        logger.info("Starting CNN wick-only retest data preparation")
        logger.info("=" * 80)

        df = self.load_historical_data()
        candles = self.df_to_candles(df)
        order_blocks = self.ob_detector.detect_order_blocks(candles)
        raw_dataset = self._build_samples(candles, order_blocks)
        if not raw_dataset:
            raise RuntimeError("No CNN samples were generated from the M15 data.")

        selected_dataset = self._select_training_samples(raw_dataset)
        self._render_images(candles, selected_dataset)
        train_data, val_data, test_data = self._split_dataset(selected_dataset, train_ratio, val_ratio)

        if self.clean_output:
            self._clean_output_dir()
        self._create_output_dirs()

        self._save_dataset(train_data, "train")
        self._save_dataset(val_data, "validation")
        self._save_dataset(test_data, "test")
        stats = self._save_statistics(
            full_dataset=raw_dataset,
            selected_dataset=selected_dataset,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
        )

        logger.info("=" * 80)
        logger.info("Data preparation complete")
        logger.info("=" * 80)
        return stats

    def _build_samples(
        self,
        candles: List[Candle],
        order_blocks: List[OrderBlock],
    ) -> List[Dict[str, Any]]:
        dataset: List[Dict[str, Any]] = []

        for idx, ob in enumerate(order_blocks):
            if idx % 250 == 0:
                logger.info("Processing OB %s/%s", idx + 1, len(order_blocks))

            if ob.index + 1 >= len(candles):
                continue

            label, annotation = self.annotator.annotate_order_block(candles, ob)
            decision_index = int(annotation["decision_index"])
            if decision_index <= ob.index or decision_index >= len(candles):
                continue

            start_idx = max(0, decision_index - self.lookback_candles + 1)
            dataset.append(
                {
                    "label": label,
                    "ob": ob,
                    "annotation": annotation,
                    "chart_window": {
                        "start_index": start_idx,
                        "end_index": decision_index,
                        "start_time": candles[start_idx].time,
                        "end_time": candles[decision_index].time,
                    },
                }
            )

        logger.info("Generated %s raw samples", len(dataset))
        logger.info("Raw distribution: %s", dict(self._label_counts(dataset)))
        return dataset

    def _render_images(self, candles: List[Candle], dataset: List[Dict[str, Any]]) -> None:
        """Render chart images only after balancing/subsampling."""
        for idx, sample in enumerate(dataset):
            if idx % 100 == 0:
                logger.info("Rendering image %s/%s", idx + 1, len(dataset))

            ob: OrderBlock = sample["ob"]
            start_idx = int(sample["chart_window"]["start_index"])
            end_idx = int(sample["chart_window"]["end_index"]) + 1
            chart_candles = candles[start_idx:end_idx]
            reference_index = ob.reference_candle_index - start_idx

            sample["image"] = self.chart_generator.generate_chart_image(
                chart_candles,
                order_block={
                    "index": reference_index if reference_index >= 0 else 0,
                    "zone_high": ob.zone_high,
                    "zone_low": ob.zone_low,
                    "type": ob.type,
                },
            )

    def _select_training_samples(self, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sample in dataset:
            grouped[sample["label"]].append(sample)

        for label in LABELS:
            self.rng.shuffle(grouped[label])

        if self.balance_classes:
            available = [len(grouped[label]) for label in LABELS if grouped[label]]
            if len(available) != len(LABELS):
                logger.warning("Cannot fully balance classes because one or more labels are missing.")
                target = min(available) if available else 0
            else:
                target = min(available)
        else:
            target = None

        if self.max_samples_per_label is not None:
            target = self.max_samples_per_label if target is None else min(target, self.max_samples_per_label)

        selected: List[Dict[str, Any]] = []
        for label in LABELS:
            samples = grouped[label]
            if target is not None:
                samples = samples[:target]
            selected.extend(samples)

        self.rng.shuffle(selected)
        logger.info("Selected %s samples for training", len(selected))
        logger.info("Selected distribution: %s", dict(self._label_counts(selected)))
        return selected

    def _split_dataset(
        self,
        dataset: List[Dict[str, Any]],
        train_ratio: float,
        val_ratio: float,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
            raise ValueError("Ratios must satisfy 0 < train_ratio and train_ratio + val_ratio < 1")

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sample in dataset:
            grouped[sample["label"]].append(sample)

        train_data: List[Dict[str, Any]] = []
        val_data: List[Dict[str, Any]] = []
        test_data: List[Dict[str, Any]] = []

        for label in LABELS:
            samples = grouped[label]
            self.rng.shuffle(samples)
            count = len(samples)
            n_train = int(count * train_ratio)
            n_val = int(count * val_ratio)
            if count >= 3:
                n_train = max(1, n_train)
                n_val = max(1, n_val)
                if n_train + n_val > count - 1:
                    n_train = max(1, count - 2)
                    n_val = 1
            train_data.extend(samples[:n_train])
            val_data.extend(samples[n_train : n_train + n_val])
            test_data.extend(samples[n_train + n_val :])

        for split in (train_data, val_data, test_data):
            self.rng.shuffle(split)

        logger.info(
            "Split sizes - train: %s, validation: %s, test: %s",
            len(train_data),
            len(val_data),
            len(test_data),
        )
        return train_data, val_data, test_data

    def _clean_output_dir(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            target = self.output_dir / split
            if target.exists():
                shutil.rmtree(target)
        stats_file = self.output_dir / "dataset_statistics.json"
        if stats_file.exists():
            stats_file.unlink()

    def _create_output_dirs(self) -> None:
        for split in ("train", "validation", "test"):
            for label in LABELS:
                (self.output_dir / split / label).mkdir(parents=True, exist_ok=True)

    def _save_dataset(self, dataset: List[Dict[str, Any]], split: str) -> None:
        logger.info("Saving %s dataset", split)
        counters = Counter()
        for idx, sample in enumerate(dataset):
            label = sample["label"]
            counters[label] += 1
            sample_index = counters[label] - 1
            filename = f"{split}_{label}_{sample_index:05d}.npy"
            filepath = self.output_dir / split / label / filename
            np.save(filepath, sample["image"])

            metadata = {
                "label": label,
                "ob": asdict(sample["ob"]),
                "annotation": sample["annotation"],
                "chart_window": sample["chart_window"],
            }
            with open(filepath.with_suffix(".json"), "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=2)

        logger.info("%s distribution: %s", split, dict(self._label_counts(dataset)))

    def _save_statistics(
        self,
        full_dataset: List[Dict[str, Any]],
        selected_dataset: List[Dict[str, Any]],
        train_data: List[Dict[str, Any]],
        val_data: List[Dict[str, Any]],
        test_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        stats = {
            "raw_samples": len(full_dataset),
            "selected_samples": len(selected_dataset),
            "train_samples": len(train_data),
            "validation_samples": len(val_data),
            "test_samples": len(test_data),
            "image_size": list(self.image_size),
            "lookback_candles": self.lookback_candles,
            "retest_lookforward_candles": self.retest_lookforward_candles,
            "balance_classes": self.balance_classes,
            "max_samples_per_label": self.max_samples_per_label,
            "random_seed": self.random_seed,
            "m15_file": str(self.resolve_m15_file()),
            "raw_label_distribution": self._count_by_label(full_dataset),
            "selected_label_distribution": self._count_by_label(selected_dataset),
            "split_label_distribution": {
                "train": self._count_by_label(train_data),
                "validation": self._count_by_label(val_data),
                "test": self._count_by_label(test_data),
            },
            "annotation_reason_distribution": self._count_annotation_reasons(full_dataset),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        stats_file = self.output_dir / "dataset_statistics.json"
        with open(stats_file, "w", encoding="utf-8") as file:
            json.dump(stats, file, indent=2)

        logger.info("Statistics saved to %s", stats_file)
        return stats

    @staticmethod
    def _label_counts(dataset: Iterable[Dict[str, Any]]) -> Counter:
        return Counter(sample["label"] for sample in dataset)

    @staticmethod
    def _count_by_label(dataset: Iterable[Dict[str, Any]]) -> Dict[str, int]:
        counts = Counter(sample["label"] for sample in dataset)
        return {label: int(counts.get(label, 0)) for label in LABELS}

    @staticmethod
    def _count_annotation_reasons(dataset: Iterable[Dict[str, Any]]) -> Dict[str, int]:
        counts = Counter(sample["annotation"]["reason"] for sample in dataset)
        return {key: int(value) for key, value in sorted(counts.items())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CNN data for wick-only OB retest recognition.")
    parser.add_argument("--data-dir", default="Final_version_AI_Hackathon-main")
    parser.add_argument("--input-file", default=None, help="Explicit M15 Excel file.")
    parser.add_argument("--output-dir", default="mt5_integration/data")
    parser.add_argument("--lookback-candles", type=int, default=80)
    parser.add_argument(
        "--retest-lookforward-candles",
        type=int,
        default=96,
        help="M15 candles searched after OB formation. Use 0 to search until the end of the file.",
    )
    parser.add_argument("--min-imbalance-ratio", type=float, default=0.5)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-samples-per-label", type=int, default=None)
    parser.add_argument("--no-balance", action="store_true", help="Keep natural class distribution.")
    parser.add_argument("--keep-existing", action="store_true", help="Do not clean existing split folders first.")
    parser.add_argument(
        "--require-impulse2-direction",
        action="store_true",
        help="Require candle 3 to close in the impulse direction.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    prep = CNNDataPreparation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        input_file=args.input_file,
        lookback_candles=args.lookback_candles,
        retest_lookforward_candles=args.retest_lookforward_candles,
        min_imbalance_ratio=args.min_imbalance_ratio,
        require_impulse2_direction=args.require_impulse2_direction,
        random_seed=args.random_seed,
        clean_output=not args.keep_existing,
        balance_classes=not args.no_balance,
        max_samples_per_label=args.max_samples_per_label,
    )
    prep.prepare_dataset(train_ratio=args.train_ratio, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
