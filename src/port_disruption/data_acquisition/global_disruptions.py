import re
from datetime import timezone

import pandas
from dateutil import parser
from gdacs.api import GDACSAPIReader
from geopandas.geodataframe import GeoDataFrame
from shapely import Point, LineString


class GDACS:

    client: GDACSAPIReader

    def __init__(self):
        self.client = GDACSAPIReader()


    def get_storm_track(self, tc_event_id: str) -> GeoDataFrame:
        storm_track_points = []
        cyclone_event = self.client.get_event(
            event_type="TC",
            event_id=tc_event_id,
        )
        latest_episode = int(cyclone_event["gdacs:episodeid"])

        while True:
            try:
                cyclone_geojson = self.client.get_event(
                    event_type="TC",
                    event_id=tc_event_id,
                    episode_id=str(latest_episode),
                    source_format="geojson"
                )
                if cyclone_geojson["features"]:
                    break
                else:
                    latest_episode -= 1
            except Exception as e:
                latest_episode -= 1
            if latest_episode <= 0:
                raise Exception("No valid GDACS episode")

        for feature in cyclone_geojson["features"]:
            properties = feature["properties"]
            if re.search(r"^Point_[0-9]+", properties['Class']):
                latitude = float(properties['latitude'])
                longitude = float(properties['longitude'])
                wind_speed = float(properties['windspeed'])
                wind_gust = float(properties['windgusts'])
                pressure = float(properties['pressure'])
                timestamp = parser.parse(properties['trackdate'], dayfirst=True).replace(tzinfo=timezone.utc)
                storm_track_points.append({
                    "timestamp": timestamp,
                    "wind_speed": wind_speed,
                    "wind_gust": wind_gust,
                    "pressure": pressure,
                    "geometry": Point(longitude, latitude),
                })
        try:
            storm_track = GeoDataFrame(storm_track_points, crs='EPSG:4326')
        except Exception as e:
            print(e)
        storm_track['timestamp'] = pandas.to_datetime(storm_track['timestamp'])
        storm_track = storm_track.sort_values(by='timestamp', ascending=True).set_index("timestamp")
        return storm_track


if __name__ == "__main__":
    gdacs = GDACS()
    storm_track = gdacs.get_storm_track("1000818")
    storm_track.to_file("storm_track_points.shp", driver="ESRI Shapefile", encoding="utf-8")
    storm_track_line = GeoDataFrame(
        geometry=[LineString(storm_track.sort_values("timestamp").geometry.tolist())],
        crs=storm_track.crs
    )
    print(storm_track)
    storm_track_line.to_file("storm_track_line.shp", driver="ESRI Shapefile", encoding="utf-8")
