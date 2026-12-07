import logging
import os
from datetime import datetime
from pathlib import Path

import asf_search
from asf_search import S1Product
from dateutil.parser import parse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

class Sentinel1ImageSearchResult(BaseModel):
    timestamp: datetime
    scene_name: str
    product: S1Product

    class Config:
        arbitrary_types_allowed = True

class Sentinel1ImageSearchResults(BaseModel):
    items: list[Sentinel1ImageSearchResult]


class Sentinel1Image(BaseModel):
    timestamp: datetime
    path: str
    scene_name: str

class Sentinel1Acquisition:

    output_dir: str
    session: asf_search.ASFSession

    def __init__(
        self,
        output_dir: str = os.path.join(
            Path(__file__).resolve().parent,
            "images"
        ),
        earth_data_token: str | None = None
    ):
        if earth_data_token is None:
            earth_data_token = os.environ.get("EARTH_DATA_TOKEN", None)
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"using output path: {output_dir}")
        self.output_dir = output_dir
        self.session = asf_search.ASFSession().auth_with_token(earth_data_token)

    def search(
            self,
            wkt_aoi: str,
            start_datetime: datetime,
            end_datetime: datetime,
            flight_direction: str | None = None,
    ) -> list[Sentinel1ImageSearchResult]:
        results = asf_search.search(
            platform=[asf_search.PLATFORM.SENTINEL1],
            # high resolution (10m) dual polarity is required by flood model
            processingLevel=[asf_search.PRODUCT_TYPE.GRD_HD],
            beamMode=[asf_search.BEAMMODE.IW],
            polarization=[asf_search.POLARIZATION.VV_VH],
            flightDirection=flight_direction,

            intersectsWith=wkt_aoi,
            start=start_datetime,
            end=end_datetime
        )
        sentinel_1_image_search_results = []
        for result in results.data:
            timestamp = parse(result.properties["startTime"])
            scene_name = result.properties["sceneName"]
            sentinel_1_image_search_result = Sentinel1ImageSearchResult(
                timestamp=timestamp,
                scene_name=scene_name,
                product=result
            )
            sentinel_1_image_search_results.append(sentinel_1_image_search_result)
        return sentinel_1_image_search_results

    def download(
            self,
            sentinel_1_image_search_result: Sentinel1ImageSearchResult,
    ) -> Sentinel1Image:
        sentinel_1_image = Sentinel1Image(
            timestamp=sentinel_1_image_search_result.timestamp,
            scene_name=sentinel_1_image_search_result.scene_name,
            path=f"{self.output_dir}/{sentinel_1_image_search_result.product.properties['fileName']}",
        )
        sentinel_1_image_search_result.product.download(
            path=self.output_dir,
            session=self.session,
        )
        return sentinel_1_image
