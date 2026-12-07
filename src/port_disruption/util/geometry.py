import pyproj
from shapely.geometry import Point
from shapely import transform


def buffer_lat_lon_wkt(lat: float, lon: float, meters: float) -> str:

  # Local Azimuthal Equidistant projection centered on the point
  aeqd_proj = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

  to_meters = pyproj.Transformer.from_crs(
      "EPSG:4326", aeqd_proj, always_xy=True
  ).transform
  to_latlon = pyproj.Transformer.from_crs(
      aeqd_proj, "EPSG:4326", always_xy=True
  ).transform

  # Create point (lon, lat), buffer in meters, and convert back
  point_m = transform(Point(lon, lat), to_meters, interleaved=False)
  circle_m = point_m.buffer(meters)
  circle_latlon = transform(circle_m, to_latlon, interleaved=False)

  return circle_latlon.wkt