import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Self

import pandas
from geopandas import GeoDataFrame

from port_disruption.data_acquisition.global_disruptions import GDACS
from port_disruption.data_acquisition.portwatch import Port, DisruptionEvent, PortWatch
from port_disruption.image_acquisition.sentinel_1 import Sentinel1Acquisition, Sentinel1Image
from port_disruption.image_processing.flood_detection.sturm.preprocessing import Sentinel1Preprocessor, \
    Sentinel1PreprocessedImage
from port_disruption.image_processing.flood_detection.sturm.sturm_flood_detection import SturmFloodDetection, \
    SturmFloodDetectionResult, SturmFloodChangeDetectionResult
from port_disruption.util.files import clean_filename
from port_disruption.util.geometry import buffer_lat_lon_wkt


class PortTropicalCycloneEvent:

    port: Port
    event: TropicalCycloneEvent
    estimated_landfall: datetime
    estimated_landfall_distance: float
    port_event_output_dir: str
    aoi_wkt_point: str
    aoi_wkt_buffer: str
    sentinel_1_pre_storm_image: Sentinel1Image | None
    sentinel_1_post_storm_image: Sentinel1Image | None
    sentinel_1_pre_storm_preprocessed_image: Sentinel1PreprocessedImage = None
    sentinel_1_post_storm_preprocessed_image: Sentinel1PreprocessedImage = None
    pre_storm_sturm_flood_result: SturmFloodDetectionResult = None
    post_storm_sturm_flood_result: SturmFloodDetectionResult = None
    sturm_flood_change_detection_result: SturmFloodChangeDetectionResult = None

    def __init__(
        self,
        event: TropicalCycloneEvent,
        port: Port,
        aoi_buffer_size_meters: int = 10_000,
        output_dir: str = os.path.join(
            Path(__file__).resolve().parent,
            "output"
        ),
    ):
        self.event = event
        self.port = port
        self.aoi_wkt_point = f"POINT ({self.port.longitude} {self.port.latitude})"
        self.aoi_wkt_buffer = buffer_lat_lon_wkt(
            lat=self.port.latitude,
            lon=self.port.longitude,
            meters=aoi_buffer_size_meters
        )
        self.port_event_output_dir = os.path.join(
            output_dir,
            clean_filename(self.port.name)
        )
        os.makedirs(self.port_event_output_dir, exist_ok=True)

    @property
    def port_name(self) -> str:
        return self.port.name

    @property
    def name(self) -> str:
        return f"{self.port_name} {self.event.name}"

    def load_sentinel_1_imagery(self):
        acquisition = Sentinel1Acquisition(
            output_dir=self.port_event_output_dir,
        )
        sentinel_1_post_storm_image_search_results = acquisition.search(
            start_datetime=self.estimated_landfall,
            end_datetime=self.estimated_landfall + timedelta(days=24),
            wkt_aoi=self.aoi_wkt_point,
        )
        if not sentinel_1_post_storm_image_search_results:
            raise ValueError(f"No post-storm sentinel-1 images found for {self.name}")
        sentinel_1_post_storm_image_result = sorted(
            sentinel_1_post_storm_image_search_results,
            key=lambda x: x.timestamp
        )[0]
        sentinel_1_pre_storm_image_search_results = acquisition.search(
            start_datetime=self.estimated_landfall - timedelta(days=27),
            end_datetime=self.estimated_landfall - timedelta(days=3),
            flight_direction=sentinel_1_post_storm_image_result.product.properties["flightDirection"],
            wkt_aoi=self.aoi_wkt_point,
        )
        if not sentinel_1_pre_storm_image_search_results:
            sentinel_1_pre_storm_image_search_results = acquisition.search(
                start_datetime=self.estimated_landfall - timedelta(days=27),
                end_datetime=self.estimated_landfall - timedelta(days=3),
                flight_direction=None,
                wkt_aoi=self.aoi_wkt_point,
            )
            if not sentinel_1_pre_storm_image_search_results:
                raise ValueError(f"No pre-storm sentinel-1 images found for {self.name}")
        sentinel_1_pre_storm_image_result = sorted(
            sentinel_1_pre_storm_image_search_results,
            key=lambda x: x.timestamp
        )[-1]
        self.sentinel_1_pre_storm_image = acquisition.download(
            sentinel_1_image_search_result=sentinel_1_pre_storm_image_result
        )
        self.sentinel_1_post_storm_image = acquisition.download(
            sentinel_1_image_search_result=sentinel_1_post_storm_image_result
        )

    def preprocess_sentinel_1_imagery(self):
        preprocessor = Sentinel1Preprocessor()
        pre_storm_output_filename = "-".join([
            clean_filename(self.name),
            "pre",
            self.sentinel_1_pre_storm_image.timestamp.strftime("%Y%m%d%H%M"),
        ]) + ".tif"
        self.sentinel_1_pre_storm_preprocessed_image = preprocessor.run_snap_graph(
            input_scene=self.sentinel_1_pre_storm_image.path,
            output_tif=f"{self.port_event_output_dir}/{pre_storm_output_filename}",
            wkt_aoi=self.aoi_wkt_buffer,
            overwrite=False, #TODO
        )
        post_storm_output_filename = "-".join([
            clean_filename(self.name),
            "post",
            self.sentinel_1_post_storm_image.timestamp.strftime("%Y%m%d%H%M"),
        ]) + ".tif"
        self.sentinel_1_post_storm_preprocessed_image = preprocessor.run_snap_graph(
            input_scene=self.sentinel_1_post_storm_image.path,
            output_tif=f"{self.port_event_output_dir}/{post_storm_output_filename}",
            wkt_aoi=self.aoi_wkt_buffer,
            overwrite=False, #TODO
        )

    def load_sturm_flood_predictions(self, probability_threshold: float = 0.5):
        model = SturmFloodDetection(
            output_dir=self.port_event_output_dir,
        )
        self.pre_storm_sturm_flood_result = model.run_inference_on_scene(
            scene_path=self.sentinel_1_pre_storm_preprocessed_image.path,
            score_threshold=probability_threshold,
            remove_tiles_dirs=True,
            overwrite=False,#TODO
        )
        self.post_storm_sturm_flood_result = model.run_inference_on_scene(
            scene_path=self.sentinel_1_post_storm_preprocessed_image.path,
            score_threshold=probability_threshold,
            remove_tiles_dirs=True,
            overwrite=False, #TODO
        )
        self.sturm_flood_change_detection_result = model.run_sturm_flood_change_detection(
            pre_storm_result=self.pre_storm_sturm_flood_result,
            post_storm_result=self.post_storm_sturm_flood_result,
        )

    def load_estimated_landfall(self):
        storm_track = self.event.storm_track
        closest_time = storm_track.distance(self.port.point).idxmin()
        min_dist = storm_track.distance(self.port.point).min()
        landfall_time = closest_time.to_pydatetime()
        landfall_distance = min_dist
        self.estimated_landfall = landfall_time
        self.estimated_landfall_distance = landfall_distance

    @property
    def metadata(self) -> dict:
        return {
            "event_name": self.event.name,
            "event_disruption_id": self.event.event.id,
            "event_description": self.event.event.description,
            "event_start_date": self.event.event.start_date,
            "event_end_date": self.event.event.end_date,
            "event_affected_port_count": self.event.event.affected_port_count,
            "port_event_name": self.name,
            "port_name": self.port.name,
            "longitude": self.port.longitude,
            "latitude": self.port.latitude,
            "estimated_landfall_timestamp": self.estimated_landfall,
            "estimated_landfall_distance": self.estimated_landfall_distance,
            "sentinel_1_post_storm_lag": int((
                self.sentinel_1_post_storm_image.timestamp - self.estimated_landfall
            ).total_seconds() / 60 / 60),
            "flooded_land_ratio": self.sturm_flood_change_detection_result.flooded_land_ratio,
            "sturm_flood_change_detection_image": self.sturm_flood_change_detection_result.change_detection_path

            # storm track shapefile
        }




class TropicalCycloneEvent:

    event: DisruptionEvent
    port_events: list[PortTropicalCycloneEvent]
    storm_track: GeoDataFrame | None
    event_output_dir: str

    def __init__(
        self,
        event: DisruptionEvent,
        output_dir: str = os.path.join(
            Path(__file__).resolve().parent,
            "output"
        ),
    ):
        self.event = event
        self.ports = event.affected_ports
        self.event_output_dir = os.path.join(
            output_dir,
            clean_filename(self.name)
        )
        os.makedirs(self.event_output_dir, exist_ok=True)
        self.port_events = self._load_port_events()

    def _load_port_events(self) -> list[PortTropicalCycloneEvent]:
        return [
            PortTropicalCycloneEvent(
                event=self,
                port=port,
                output_dir=self.event_output_dir
            )
            for port in self.ports
        ]

    def load_storm_track(self):
        gdacs = GDACS()
        self.storm_track = gdacs.get_storm_track(tc_event_id=str(self.event.id))

    def load_estimated_landfall(self):
        for port_event in self.port_events:
            port_event.load_estimated_landfall()

    def load_sentinel_1_imagery(
            self,
    ):
        for port_event in self.port_events:
            port_event.load_sentinel_1_imagery()

    def preprocess_sentinel_1_imagery(
            self,
    ):
        for port_event in self.port_events:
            port_event.preprocess_sentinel_1_imagery()

    def load_sturm_flood_predictions(
            self,
            probability_threshold: float = 0.5,
    ):
        for port_event in self.port_events:
            port_event.load_sturm_flood_predictions(
                probability_threshold=probability_threshold,
            )

    @property
    def metadata(self) -> pandas.DataFrame:
        metadata = pandas.DataFrame([
            port_event.metadata
            for port_event in self.port_events
        ])
        storm_track_shapefile_relative = f"storm_track/{clean_filename(self.name)}-storm-track.shp"
        os.makedirs(Path(self.event_output_dir) / Path(storm_track_shapefile_relative).parent, exist_ok=True)
        storm_track_shapefile_path = os.path.join(
            self.event_output_dir,
            storm_track_shapefile_relative
        )
        self.storm_track.to_file(storm_track_shapefile_path, driver="ESRI Shapefile")
        metadata["storm_track_shapefile"] = storm_track_shapefile_relative
        return metadata

    def write_metadata(self):
        self.metadata.to_csv(
            os.path.join(
                self.event_output_dir,
                f"{clean_filename(self.name)}-metadata.csv"
            ),
            index=False,
        )


    @property
    def name(self) -> str:
        return self.event.name


    @classmethod
    def by_event_id(cls, event_id: int, output_dir: str) -> Self:
        portwatch = PortWatch()
        event = portwatch.get_tropical_cyclone_event_by_id(event_id)
        return TropicalCycloneEvent(
            event=event,
            output_dir=output_dir
        )
