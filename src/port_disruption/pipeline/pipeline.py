import logging
import os
import sys
from pathlib import Path

import pandas

from port_disruption.data_acquisition.portwatch import PortWatch
from port_disruption.pipeline.port_tc_event import TropicalCycloneEvent
from port_disruption.util.task_logger import log_task

logger = logging.getLogger(__name__)

class PortDisruptionPipeline:

    output_dir: str

    def __init__(
            self,
            output_dir: str = os.path.join(
                Path(__file__).resolve().parent,
                "output"
            ),
    ):
        self.output_dir = output_dir

    def process_tropical_cyclone_events(self, cyclone_events: list[TropicalCycloneEvent]):
        for i, cyclone_event in enumerate(cyclone_events):
            with log_task(
                f"Processing event {i+1}/{len(cyclone_events)} - {cyclone_event.name}",
                logger=logger,
            ):
                self.process_tropical_cyclone_event(cyclone_event)
        all_metadata = pandas.concat([
            cyclone_event.metadata
            for cyclone_event in cyclone_events
        ])
        all_metadata.to_csv(
            os.path.join(
                self.output_dir,
                f"port-disruptions-metadata.csv"
            ),
            index=False,
        )

    def process_tropical_cyclone_event(self, cyclone_event: TropicalCycloneEvent):
        cyclone_event.load_storm_track()
        cyclone_event.load_estimated_landfall()
        cyclone_event.load_sentinel_1_imagery()
        cyclone_event.preprocess_sentinel_1_imagery()
        cyclone_event.load_sturm_flood_predictions()
        cyclone_event.write_metadata()


if __name__ == "__main__":
    portwatch = PortWatch()

    yaas_21 = 1000784
    PortDisruptionPipeline(output_dir="india").process_tropical_cyclone_events([
        TropicalCycloneEvent.by_event_id(
            event_id=yaas_21,
            output_dir="india"
        ),
    ])
    sys.exit(0)

    all_events = portwatch.get_tropical_cyclone_events()
    all_usa_events = [
        TropicalCycloneEvent.by_event_id(
            event_id=event.id,
            output_dir="usa"
        )
        for event in all_events
        if (event.country and "United States" in event.country)
    ]
    pipeline = PortDisruptionPipeline(
        output_dir="usa"
    )
    pipeline.process_tropical_cyclone_events(all_usa_events)

    all_india_events = [
        TropicalCycloneEvent.by_event_id(
            event_id=event.id,
            output_dir="india"
        )
        for event in all_events
        if (event.country and "India" in event.country)
    ]
    pipeline = PortDisruptionPipeline(
        output_dir="india"
    )
    pipeline.process_tropical_cyclone_events(all_india_events)

    all_china_events = [
        TropicalCycloneEvent.by_event_id(
            event_id=event.id,
            output_dir="china"
        )
        for event in all_events
        if (event.country and "China" in event.country)
    ]
    pipeline = PortDisruptionPipeline(
        output_dir="china"
    )
    pipeline.process_tropical_cyclone_events(all_china_events)
