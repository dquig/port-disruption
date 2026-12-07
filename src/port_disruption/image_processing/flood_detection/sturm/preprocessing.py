import logging
import os
import subprocess
from pathlib import Path
from typing import Final

import numpy
import rasterio
from pydantic import BaseModel

logger = logging.getLogger(__name__)

class Sentinel1PreprocessedImage(BaseModel):
    path: str
    raw_path: str
    wkt_aoi: str

class Sentinel1Preprocessor:

    gpt_path: Final[str] = "/Applications/esa-snap/bin/gpt"
    xml_graph: Final[str] = os.path.join(
        Path(__file__).resolve().parent,
        "data/s1_sturm_preprocess.xml"
    )

    def __init__(self):
        ...

    def run_snap_graph(
        self,
        input_scene: str,
        output_tif: str,
        wkt_aoi: str,
        overwrite: bool = False
    ) -> Sentinel1PreprocessedImage:
        if os.path.exists(output_tif) and not overwrite:
            logger.info(f"{output_tif} already exists, skipping")
        else:
            cmd = [
                self.gpt_path,
                self.xml_graph,
                f"-Pinput_file={input_scene}",
                f"-Poutput_file={output_tif}",
                f"-Pwkt_aoi={wkt_aoi}",
                "-q", "6",
                "-c", "16G",
                "-x"
            ]
            logger.info(f"Running SNAP GPT command: {cmd}")
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(f"SNAP GPT failed for {input_scene}:\n{result.stderr}")
            logger.info(f"Successfully processed: {output_tif}")


        """
        SNAP uses nodata value of 0 when using terrain correction mode.
        This is a valid backscatter value, so remap to null and properly
        set nodata value.
        """
        with rasterio.open(output_tif) as src:
            data = src.read().astype("float32")
            data[data == 0] = numpy.nan
            profile = src.profile.copy()
            profile.update(
                dtype="float32",
                nodata=numpy.nan,
            )
        with rasterio.open(output_tif, "w", **profile) as dst:
            dst.write(data)

        return Sentinel1PreprocessedImage(
            path=output_tif,
            raw_path=input_scene,
            wkt_aoi=wkt_aoi,
        )
