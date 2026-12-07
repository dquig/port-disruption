import logging
import os
import shutil
from pathlib import Path
from typing import Final

import numpy
import rasterio
from keras import Model
from pydantic import BaseModel
from rasterio.coords import BoundingBox
from rasterio.windows import from_bounds
from sturm_flood.arch.model import unet_model
from sturm_flood.utils.utility import write_geotiff
from tqdm import tqdm

from port_disruption.util.tiling import Tiler

logger = logging.getLogger(__name__)

class SturmFloodDetectionResult(BaseModel):
    preprocessed_path: str
    binary_path: str
    probability_path: str

class SturmFloodChangeDetectionResult(BaseModel):
    flooded_land_ratio: float | None
    change_detection_path: str | None

class SturmFloodDetection:

    sentinel_1_weights_path: Final[str] =  os.path.join(
        Path(__file__).resolve().parent,
        "data/unet/1/model_weights.hdf5"
    )
    sentinel_1_input_shape: Final[tuple[int, int, int]] = (128, 128, 2)
    sentinel_1_num_blocks: Final[int] = 6
    sentinel_1_model: Model
    output_dir: str
    tiles_dir: str
    binary_tiles_output_dir: str
    probability_tiles_output_dir: str

    def __init__(
        self,
        output_dir: str = os.path.join(
            Path(__file__).resolve().parent,
            "output"
        )
    ):
        self.sentinel_1_model = self._build_unet_model(
            input_shape=self.sentinel_1_input_shape,
            num_blocks=self.sentinel_1_num_blocks,
            weights_path=self.sentinel_1_weights_path
        )
        self.output_dir = output_dir
        self.tiles_dir = os.path.join(
            output_dir,
            "tiles",
        )
        self.binary_tiles_output_dir = os.path.join(
            output_dir,
            "sturm_binary_tiles",
        )
        self.probability_tiles_output_dir = os.path.join(
            output_dir,
            "sturm_probability_tiles",
        )


    def run_inference_on_scene(
        self,
        scene_path: str,
        score_threshold: float,
        overwrite: bool,
        remove_tiles_dirs: bool
    ) -> SturmFloodDetectionResult:
        scene_path = Path(scene_path)
        scene_tiles_dir = os.path.join(self.tiles_dir, scene_path.stem)
        scene_binary_dir = os.path.join(self.binary_tiles_output_dir, scene_path.stem)
        scene_probability_dir = os.path.join(self.probability_tiles_output_dir, scene_path.stem)
        sturm_binary_file = os.path.join(
            self.output_dir,
            f"sturm-flood-binary-{scene_path.stem}.tif"
        )
        sturm_probability_file = os.path.join(
            self.output_dir,
            f"sturm-flood-probability-{scene_path.stem}.tif"
        )
        if (
            os.path.exists(sturm_binary_file)
            and os.path.exists(sturm_probability_file)
            and not overwrite
        ):
            logger.info("Sturm files already exist, skipping.")

        else:
            os.makedirs(scene_binary_dir, exist_ok=True)
            os.makedirs(scene_probability_dir, exist_ok=True)

            tiler = Tiler()
            tiler.tile_raster(
                input_path=str(scene_path),
                output_dir=scene_tiles_dir,
            )

            for tile in tqdm(
                list(Path(scene_tiles_dir).iterdir()),
                f"Running STURM Flood model inference on scene {scene_path.stem}",
            ):
                tile_stem = tile.stem
                tile_binary_path = os.path.join(
                    scene_binary_dir,
                    f"{tile_stem}.tif"
                )
                tile_probability_path = os.path.join(
                    scene_probability_dir,
                    f"{tile_stem}.tif"
                )
                self._run_inference_on_tile(
                    tile=tile,
                    score_threshold=score_threshold,
                    binary_output_path=tile_binary_path,
                    probability_output_path=tile_probability_path
                )

            tiler.reassemble_tiles(
                reference_path=str(scene_path),
                tiles_dir=scene_binary_dir,
                output_path=sturm_binary_file,
            )
            tiler.reassemble_tiles(
                reference_path=str(scene_path),
                tiles_dir=scene_probability_dir,
                output_path=sturm_probability_file,
            )
        if remove_tiles_dirs:
            shutil.rmtree(self.tiles_dir, ignore_errors=True)
            shutil.rmtree(self.probability_tiles_output_dir, ignore_errors=True)
            shutil.rmtree(self.binary_tiles_output_dir, ignore_errors=True)

        return SturmFloodDetectionResult(
            binary_path=sturm_binary_file,
            probability_path=sturm_probability_file,
            preprocessed_path=str(scene_path)
        )

    def run_sturm_flood_change_detection(
        self,
        pre_storm_result: SturmFloodDetectionResult,
        post_storm_result: SturmFloodDetectionResult,
    ):
        with (
            rasterio.open(pre_storm_result.binary_path) as pre_src,
            rasterio.open(post_storm_result.binary_path) as post_src
        ):

            left = max(pre_src.bounds.left, post_src.bounds.left)
            bottom = max(pre_src.bounds.bottom, post_src.bounds.bottom)
            right = min(pre_src.bounds.right, post_src.bounds.right)
            top = min(pre_src.bounds.top, post_src.bounds.top)

            if left >= right or bottom >= top:
                raise ValueError("Rasters do not geographically overlap.")

            overlap_bounds = BoundingBox(left=left, bottom=bottom, right=right, top=top)

            win_pre = from_bounds(*overlap_bounds, transform=pre_src.transform).round_offsets().round_lengths()
            win_post = from_bounds(*overlap_bounds, transform=post_src.transform).round_offsets().round_lengths()

            pre_storm_water_mask = pre_src.read(window=win_pre)
            post_storm_water_mask = post_src.read(window=win_post)
            overlap_transform = pre_src.window_transform(win_pre)
            profile = pre_src.profile

        sturm_file = os.path.join(
            self.output_dir,
            f"sturm-flood-{Path(post_storm_result.preprocessed_path).stem}.tif"
        )

        nodata = 255
        flood_data = self.classify_change_detection_pixels(
            pre_storm_pixels=pre_storm_water_mask,
            post_storm_pixels=post_storm_water_mask,
            nodata_value=nodata,
        )

        profile.update(
            dtype=rasterio.uint8,
            width=win_pre.width,
            height=win_pre.height,
            transform=overlap_transform,
            nodata=nodata,
        )

        with rasterio.open(sturm_file, "w", **profile) as dst:
            dst.write(flood_data)

        values, counts = numpy.unique(flood_data, return_counts=True)
        pixel_counts = dict(zip(values, counts))
        land_pixels = pixel_counts.get(0, None)
        flood_pixels = pixel_counts.get(2, None)
        if land_pixels:
            flooded_land_ratio = flood_pixels / land_pixels
        else:
            flooded_land_ratio = None
        return SturmFloodChangeDetectionResult(
            flooded_land_ratio=flooded_land_ratio,
            change_detection_path=sturm_file,
        )

    def classify_change_detection_pixels(
        self,
        pre_storm_pixels: numpy.ndarray,
        post_storm_pixels: numpy.ndarray,
        nodata_value: int
    ) -> numpy.ndarray:
        NO_WATER_CLASS = 0
        WATER_CLASS = 1
        FLOOD_CLASS = 2
        null_data_indices = numpy.where(
            (pre_storm_pixels == nodata_value)
            | (post_storm_pixels == nodata_value)
        )
        no_water_indices = numpy.where(
            (pre_storm_pixels == NO_WATER_CLASS)
            & (post_storm_pixels == NO_WATER_CLASS)
        )
        permanent_water_indices = numpy.where(
            (pre_storm_pixels == WATER_CLASS)
        )
        flood_water_indices = numpy.where(
            (pre_storm_pixels == NO_WATER_CLASS)
            & (post_storm_pixels == WATER_CLASS)
        )
        change_detection_pixels = numpy.empty_like(pre_storm_pixels)
        change_detection_pixels[no_water_indices] = NO_WATER_CLASS
        change_detection_pixels[permanent_water_indices] = WATER_CLASS
        change_detection_pixels[flood_water_indices] = FLOOD_CLASS
        change_detection_pixels[null_data_indices] = nodata_value
        return change_detection_pixels


    def _run_inference_on_tile(
            self,
            tile: Path,
            score_threshold: float,
            binary_output_path: str,
            probability_output_path: str,
    ):
        with rasterio.open(tile) as src:
            input_data = src.read(out_dtype=numpy.float32).transpose(1, 2, 0)
            reference_profile = src.profile.copy()
            reference_transform = src.transform
            reference_crs = src.crs


        def rescale_custom(arr, custom_min, custom_max, clip=True):
            scaled = (arr - custom_min) / (custom_max - custom_min)
            if clip:
                scaled = numpy.clip(scaled, 0.0, 1.0)
            return scaled

        has_nan = numpy.isnan(input_data).any()
        input_data = rescale_custom(input_data, -30, 10, clip=True)

        prediction_probs = self.sentinel_1_model.predict(numpy.expand_dims(input_data, axis=0))[0]
        binary_prediction = (
                numpy.where(
                    numpy.isnan(prediction_probs).any(axis=-1),
                    255,
                    prediction_probs[:, :, 1] > score_threshold
                )
        ).astype(numpy.uint8)
        no_data_value = 255

        write_geotiff(
            probability_output_path,
            prediction_probs,
            reference_profile,
            transform=reference_transform,
            crs=reference_crs,
            dtype=rasterio.float32
        )
        binary_profile = reference_profile.copy()
        binary_profile.update(
            nodata=no_data_value,
        )
        write_geotiff(
            binary_output_path,
            binary_prediction,
            binary_profile,
            transform=reference_transform,
            crs=reference_crs,
            dtype=rasterio.uint8
        )


    @staticmethod
    def _build_unet_model(
            input_shape: tuple[int, int, int],
            num_blocks: int,
            weights_path: str
    ) -> Model:
        model = unet_model(
            n_classes=2,
            tile_width=input_shape[0],
            tile_height=input_shape[1],
            n_bands=input_shape[2],
            n_blocks=num_blocks,
            class_weight_list=[1, 1],
            normalize_inputs=False
        )
        model.load_weights(weights_path)
        return model

if __name__ == "__main__":
    model = SturmFloodDetection()
    model.run_sturm_flood_change_detection(
        pre_storm_result=SturmFloodDetectionResult(
            preprocessed_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/canaveral-harbor-tropical-cyclone-milton-24-pre-202410032329.tif",
            binary_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/sturm-flood-binary-canaveral-harbor-tropical-cyclone-milton-24-pre-202410032329.tif",
            probability_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/sturm-flood-probability-canaveral-harbor-tropical-cyclone-milton-24-pre-202410032329.tif"
        ),
        post_storm_result=SturmFloodDetectionResult(
            preprocessed_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/canaveral-harbor-tropical-cyclone-milton-24-post-202410111126.tif",
            binary_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/sturm-flood-binary-canaveral-harbor-tropical-cyclone-milton-24-post-202410111126.tif",
            probability_path="/Users/dquigley/dev/salemstate/port-disruption/src/port_disruption/pipeline/usa/tropical-cyclone-milton-24/canaveral-harbor/sturm-flood-probability-canaveral-harbor-tropical-cyclone-milton-24-post-202410111126.tif"
        )
    )