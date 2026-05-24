"""
Offline HTML visualizer for M15 wick-only order-block retest samples.

This mirrors the replay idea from Final_version_AI_Hackathon-main while staying
self-contained in mt5_integration. It produces a static Bokeh HTML file with
candles, order-block zones, and the first retouch candle.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from mt5_integration.cnn.cnn_data_preparation import (  # noqa: E402
    CNNDataPreparation,
    Candle,
    LABELS,
    OrderBlock,
)


logger = logging.getLogger(__name__)


def _import_bokeh():
    try:
        from bokeh.io import output_file, save
        from bokeh.layouts import column
        from bokeh.models import BoxAnnotation, ColumnDataSource, Div, HoverTool, Span
        from bokeh.plotting import figure
    except ImportError as exc:
        raise SystemExit(
            "Bokeh is required for offline visualization. Install it with: pip install bokeh"
        ) from exc
    return output_file, save, column, BoxAnnotation, ColumnDataSource, Div, HoverTool, Span, figure


class OfflineRetestVisualizer:
    """Build visual inspection reports for generated wick-only retest candidates."""

    def __init__(
        self,
        data_dir: str = "Final_version_AI_Hackathon-main",
        input_file: Optional[str] = None,
        min_imbalance_ratio: float = 0.5,
        retest_lookforward_candles: int = 96,
        require_impulse2_direction: bool = False,
    ):
        self.prep = CNNDataPreparation(
            data_dir=data_dir,
            input_file=input_file,
            min_imbalance_ratio=min_imbalance_ratio,
            retest_lookforward_candles=retest_lookforward_candles,
            require_impulse2_direction=require_impulse2_direction,
            clean_output=False,
            balance_classes=False,
        )

    def collect_setups(
        self,
        day: Optional[str] = None,
        label: str = "ALL",
        limit: int = 20,
        candles_shown: int = 120,
    ) -> tuple[List[Candle], List[Dict[str, Any]]]:
        """Detect and annotate setups, then filter them for visualization."""
        df = self.prep.load_historical_data()
        candles = self.prep.df_to_candles(df)
        order_blocks = self.prep.ob_detector.detect_order_blocks(candles)
        setups: List[Dict[str, Any]] = []

        label_filter = label.upper()
        for ob in order_blocks:
            if ob.index + 1 >= len(candles):
                continue

            sample_label, annotation = self.prep.annotator.annotate_order_block(candles, ob)
            if label_filter != "ALL" and sample_label != label_filter:
                continue

            decision_index = int(annotation["decision_index"])
            decision_date = self._to_datetime(candles[decision_index].time).date().isoformat()
            if day and decision_date != day:
                continue

            start_index = max(0, decision_index - candles_shown + 1)
            end_index = decision_index
            setups.append(
                {
                    "label": sample_label,
                    "ob": ob,
                    "annotation": annotation,
                    "start_index": start_index,
                    "end_index": end_index,
                    "decision_date": decision_date,
                }
            )
            if len(setups) >= limit:
                break

        return candles, setups

    def save_html(
        self,
        output_html: str,
        day: Optional[str] = None,
        label: str = "ALL",
        limit: int = 20,
        candles_shown: int = 120,
        symbol: str = "XAUUSD",
    ) -> Path:
        """Create the offline HTML report and return its path."""
        (
            output_file,
            save,
            column,
            BoxAnnotation,
            ColumnDataSource,
            Div,
            HoverTool,
            Span,
            figure,
        ) = _import_bokeh()

        candles, setups = self.collect_setups(
            day=day,
            label=label,
            limit=limit,
            candles_shown=candles_shown,
        )
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_file(str(output_path), title=f"{symbol} OB retest offline report")

        counts = {name: 0 for name in LABELS}
        for setup in setups:
            counts[setup["label"]] += 1

        header = Div(
            text=(
                f"<h2>{symbol} M15 wick-only order-block retest report</h2>"
                f"<p>Day: {day or 'all'} | Filter: {label.upper()} | "
                f"Displayed: {len(setups)} | Counts: {counts}</p>"
            )
        )
        figures = [header]

        if not setups:
            figures.append(Div(text="<p>No setup matched the selected filters.</p>"))
            save(column(*figures, sizing_mode="stretch_width"))
            logger.info("Saved empty visual report to %s", output_path)
            return output_path

        for setup_index, setup in enumerate(setups, start=1):
            figures.append(
                self._build_setup_figure(
                    setup_index=setup_index,
                    setup=setup,
                    candles=candles,
                    BoxAnnotation=BoxAnnotation,
                    ColumnDataSource=ColumnDataSource,
                    HoverTool=HoverTool,
                    Span=Span,
                    figure=figure,
                    symbol=symbol,
                )
            )

        save(column(*figures, sizing_mode="stretch_width"))
        logger.info("Saved visual report to %s", output_path)
        return output_path

    def _build_setup_figure(
        self,
        setup_index: int,
        setup: Dict[str, Any],
        candles: List[Candle],
        BoxAnnotation,
        ColumnDataSource,
        HoverTool,
        Span,
        figure,
        symbol: str,
    ):
        ob: OrderBlock = setup["ob"]
        annotation = setup["annotation"]
        start_index = setup["start_index"]
        end_index = setup["end_index"]
        window = candles[start_index : end_index + 1]

        times = [self._to_datetime(candle.time) for candle in window]
        opens = [candle.open for candle in window]
        highs = [candle.high for candle in window]
        lows = [candle.low for candle in window]
        closes = [candle.close for candle in window]
        colors = ["#26a69a" if close >= open_ else "#ef5350" for open_, close in zip(opens, closes)]
        top = [max(open_, close) for open_, close in zip(opens, closes)]
        bottom = [min(open_, close) for open_, close in zip(opens, closes)]
        body_height = [max(abs(close - open_), 1e-6) for open_, close in zip(opens, closes)]

        source = ColumnDataSource(
            {
                "time": times,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "color": colors,
                "top": top,
                "bottom": bottom,
                "body_height": body_height,
            }
        )

        decision_time = self._to_datetime(candles[int(annotation["decision_index"])].time)
        title = (
            f"{setup_index}. {symbol} {setup['label']} | {ob.type} | "
            f"{annotation['reason']} | first touch {decision_time:%Y-%m-%d %H:%M}"
        )
        fig = figure(
            title=title,
            x_axis_type="datetime",
            height=360,
            sizing_mode="stretch_width",
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )
        fig.segment("time", "high", "time", "low", color="color", source=source, line_width=1)
        fig.vbar(
            "time",
            width=12 * 60 * 1000,
            top="top",
            bottom="bottom",
            fill_color="color",
            line_color="color",
            source=source,
        )

        zone_color = "#26a69a" if ob.type == "bullish" else "#ef5350"
        zone_left = self._to_datetime(candles[ob.reference_candle_index].time)
        zone_right = self._to_datetime(candles[min(end_index, int(annotation["decision_index"]))].time)
        fig.add_layout(
            BoxAnnotation(
                left=zone_left,
                right=zone_right,
                bottom=ob.zone_low,
                top=ob.zone_high,
                fill_color=zone_color,
                fill_alpha=0.14,
                line_color=zone_color,
                line_alpha=0.45,
            )
        )

        self._add_price_span(fig, Span, ob.zone_high, zone_color, "dashed")
        self._add_price_span(fig, Span, ob.zone_low, zone_color, "dashed")

        retest_index = annotation.get("retest_index")
        if retest_index is not None:
            self._add_time_span(fig, Span, candles[retest_index].time, "#f9a825", "dotted")

        hover = HoverTool(
            tooltips=[
                ("time", "@time{%F %H:%M}"),
                ("open", "@open{0.00}"),
                ("high", "@high{0.00}"),
                ("low", "@low{0.00}"),
                ("close", "@close{0.00}"),
            ],
            formatters={"@time": "datetime"},
            mode="vline",
        )
        fig.add_tools(hover)
        fig.xaxis.axis_label = "M15 time"
        fig.yaxis.axis_label = "Price"
        return fig

    @staticmethod
    def _add_time_span(fig, Span, timestamp: int, color: str, dash: str) -> None:
        fig.add_layout(
            Span(
                location=OfflineRetestVisualizer._to_datetime(timestamp),
                dimension="height",
                line_color=color,
                line_dash=dash,
                line_width=2,
            )
        )

    @staticmethod
    def _add_price_span(fig, Span, price: float, color: str, dash: str) -> None:
        fig.add_layout(
            Span(
                location=price,
                dimension="width",
                line_color=color,
                line_dash=dash,
                line_width=1,
                line_alpha=0.85,
            )
        )

    @staticmethod
    def _to_datetime(timestamp: int) -> datetime:
        return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).replace(tzinfo=None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an offline wick-only retest HTML report.")
    parser.add_argument("--data-dir", default="Final_version_AI_Hackathon-main")
    parser.add_argument("--input-file", default=None, help="Explicit M15 Excel file.")
    parser.add_argument("--output-html", default="mt5_integration/logs/offline_retest_report.html")
    parser.add_argument("--day", default=None, help="Decision day filter, for example 2020-08-28.")
    parser.add_argument("--label", default="ALL", choices=["ALL", *LABELS])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--candles-shown", type=int, default=120)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--min-imbalance-ratio", type=float, default=0.5)
    parser.add_argument(
        "--retest-lookforward-candles",
        type=int,
        default=96,
        help="M15 candles searched after OB formation. Use 0 to search until the end of the file.",
    )
    parser.add_argument("--require-impulse2-direction", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    visualizer = OfflineRetestVisualizer(
        data_dir=args.data_dir,
        input_file=args.input_file,
        min_imbalance_ratio=args.min_imbalance_ratio,
        retest_lookforward_candles=args.retest_lookforward_candles,
        require_impulse2_direction=args.require_impulse2_direction,
    )
    path = visualizer.save_html(
        output_html=args.output_html,
        day=args.day,
        label=args.label,
        limit=args.limit,
        candles_shown=args.candles_shown,
        symbol=args.symbol,
    )
    print(f"Offline report saved to: {path}")


if __name__ == "__main__":
    main()
