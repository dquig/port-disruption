import logging
from datetime import date, datetime
from enum import StrEnum
from typing import Final

from dateutil import parser
from openbb import obb
from openbb_imf.models.disruption_events import ImfDisruptionEventsData
from openbb_imf.models.port_info import ImfPortInfoData
from pydantic import BaseModel
from shapely import Point

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class DisruptionEventType(StrEnum):
    TROPICAL_CYCLONE = "TC"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def _missing_(cls, value: object):
        return cls.UNKNOWN

class Port(BaseModel):
    code: str
    name: str
    continent: str
    country: str
    latitude: float
    longitude: float
    industry_top_1: str | None
    industry_top_2: str | None
    industry_top_3: str | None
    landfall_time: datetime | None = None
    landfall_distance: float | None = None
    # might be interesting, vessel counts

    @property
    def point(self) -> Point:
        return Point(self.longitude, self.latitude)

class DisruptionEvent(BaseModel):
    id: int
    name: str
    description: str
    affected_port_count: int
    affected_port_ids: list[str]
    affected_ports: list[Port]
    country: str | None
    event_type: DisruptionEventType
    start_date: date | None
    end_date: date | None
    latitude: float
    longitude: float

class TropicalCycloneDisruptionEvent(DisruptionEvent):
    event_type: Final[DisruptionEventType] = DisruptionEventType.TROPICAL_CYCLONE


class PortWatch:

    port_by_code: dict[str, Port]
    chokepoint_codes: set[str]

    def __init__(self):
        self.portwatch = obb.imf.portwatch
        self.port_by_code = {
            port.port_code: self._map_port(port)
            for port in obb.imf.port_info().results
        }
        self.chokepoint_codes = {
            chokepoint.chokepoint_code
            for chokepoint in obb.imf.chokepoint_info().results
        }

    def get_tropical_cyclone_event_by_id(self, event_id: int) -> TropicalCycloneDisruptionEvent:
        event = next(
            (
                event
                for event in self.portwatch.disruption_events(
                    event_type=DisruptionEventType.TROPICAL_CYCLONE.value
                ).results
                if event.eventid == event_id
            ),
            None
        )
        if not event:
            raise ValueError(f"No tropical cyclone event with eventid {event_id}")
        return self._map_tropical_cyclone_event(event)

    def get_tropical_cyclone_events(self) -> list[TropicalCycloneDisruptionEvent]:
        return [
            self._map_tropical_cyclone_event(event)
            for event in self.portwatch.disruption_events().results
            if event.eventtype == DisruptionEventType.TROPICAL_CYCLONE.value
        ]

    def get_disruption_event_by_id(self, disruption_id: int) -> DisruptionEvent:
        return next(
            self._map_disruption_event(event)
            for event in self.portwatch.disruption_events().results
            if event.eventid == disruption_id
        )

    def get_disruption_events_by_type(
            self,
            event_type: DisruptionEventType,
    ) -> list[DisruptionEvent]:
        imf_events = [
            event
            for event in self.portwatch.disruption_events().results
            if event.affectedports
        ]
        events = [
            self._map_disruption_event(event)
            for event in imf_events
        ]
        filtered_events = [
            event
            for event in events
            if event.event_type == event_type
        ]
        sorted_events = sorted(
            filtered_events,
            key=lambda event: event.start_date,
            reverse=True
        )
        return sorted_events

    def get_port_volume(self, port: Port) -> float:
        r = obb.imf.port_volume(port_code=port.code)
        print()

    def _map_tropical_cyclone_event(self, event: ImfDisruptionEventsData) -> TropicalCycloneDisruptionEvent:
        disruption_event = self._map_disruption_event(event)
        tropical_cyclone_event = TropicalCycloneDisruptionEvent.model_validate(
            obj=disruption_event,
            from_attributes=True
        )
        return tropical_cyclone_event

    def _map_disruption_event(self, event: ImfDisruptionEventsData) -> DisruptionEvent:
        affected_port_codes = [
            code
            for code in (
                event.affectedports.split("; ") if event.affectedports else []
            )
            if code not in self.chokepoint_codes
        ]
        affected_ports = [
            self.port_by_code[code]
            for code in affected_port_codes
        ]

        return DisruptionEvent(
            id=event.eventid,
            name=event.html_name,
            description=event.html_description,
            affected_port_count=len(affected_ports),
            affected_port_ids=affected_port_codes,
            affected_ports=affected_ports,
            country=event.country,
            event_type=DisruptionEventType(event.eventtype),
            start_date=parser.parse(event.fromdate) if event.fromdate else None,
            end_date=parser.parse(event.todate) if event.todate else None,
            latitude=event.latitude,
            longitude=event.longitude,
        )

    def _map_port(self, event: ImfPortInfoData) -> Port:
        return Port(
            code=event.port_code,
            name=event.port_name,
            continent=event.continent,
            country=event.country,
            latitude=event.latitude,
            longitude=event.longitude,
            industry_top_1=event.industry_top1,
            industry_top_2=event.industry_top2,
            industry_top_3=event.industry_top3,
        )


