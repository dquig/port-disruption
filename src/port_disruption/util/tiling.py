from pathlib import Path
import rasterio
from rasterio.windows import Window


class Tiler:

    tile_size: int

    def __init__(
        self,
        tile_size: int = 128,
    ):
        self.tile_size = tile_size

    def tile_raster(
        self,
        input_path: str,
        output_dir: str,
    ):
        """Splits a raster into uniform tiles with overlap/padding on all sides."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        with rasterio.open(input_path) as src:
            meta = src.meta.copy()

            # Step through the image by the core (unpadded) tile_size
            for row_off in range(0, src.height, self.tile_size):
                for col_off in range(0, src.width, self.tile_size):
                    # Shift window back by `pad` and expand width/height by `2 * pad`
                    win = Window(
                        col_off=col_off,
                        row_off=row_off,
                        width=self.tile_size,
                        height=self.tile_size,
                    )

                    # boundless=True automatically pads out-of-bounds edges with fill_value
                    data = src.read(
                        window=win,
                        boundless=True,
                        fill_value=src.nodata or 0
                    )

                    # Update metadata for this specific padded tile
                    tile_meta = meta.copy()
                    tile_meta.update({
                        "height": self.tile_size,
                        "width": self.tile_size,
                        "transform": src.window_transform(win),
                    })

                    tile_name = f"tile_{row_off}_{col_off}.tif"
                    with rasterio.open(
                            Path(output_dir) / tile_name, "w", **tile_meta
                    ) as dst:
                        dst.write(data)

    def reassemble_tiles(
            self,
            tiles_dir: str,
            reference_path: str,
            output_path: str,
    ):
        """Crops padding from tiles and stitches them back to the reference extent."""
        with (rasterio.open(reference_path) as ref):
            out_meta = ref.meta.copy()
            full_height, full_width = ref.height, ref.width

        first_tile_path = list(Path(tiles_dir).glob("tile_*.tif"))[0]
        with rasterio.open(first_tile_path) as tile_src:
            out_meta["dtype"] = tile_src.profile["dtype"]
            out_meta["count"] = tile_src.profile["count"]
            out_meta["nodata"] = tile_src.nodata


        with rasterio.open(output_path, "w", **out_meta) as dst:
            for tile_path in Path(tiles_dir).glob("tile_*.tif"):
                # Extract original core offsets from filename
                _, row_off, col_off = tile_path.stem.split("_")
                row_off, col_off = int(row_off), int(col_off)

                with rasterio.open(tile_path) as tile_src:
                    # Read and strip the outer `pad` border
                    data = tile_src.read()

                # Clip dimensions for edge tiles that extend past the original image
                valid_h = min(self.tile_size, full_height - row_off)
                valid_w = min(self.tile_size, full_width - col_off)

                write_win = Window(col_off, row_off, valid_w, valid_h)
                try:
                    dst.write(data[:, :valid_h, :valid_w], window=write_win)
                except Exception as e:
                    print(e)