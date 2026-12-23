import json
import math

from .base import Extractor


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class HFRadarExtractor(Extractor):
    """Convert European HFR Node ERDDAP grid tables to valid current records."""

    def extract(self, data: bytes, root_tag: str = "table") -> list[dict]:
        document = json.loads(data)
        if not isinstance(document, dict) or not isinstance(document.get(root_tag), dict):
            return []
        table = document[root_tag]
        columns = table.get("columnNames", [])
        radial = {"RDVA", "DRVA"}.issubset(columns)
        velocity_columns = ("RDVA", "DRVA") if radial else ("EWCT", "NSCT")
        if not {"time", "latitude", "longitude", "depth", "QCflag", *velocity_columns}.issubset(columns):
            return []

        records = []
        for values in table.get("rows", []):
            if len(values) != len(columns):
                continue
            row = dict(zip(columns, values))
            latitude, longitude = row["latitude"], row["longitude"]
            first, second = (row[column] for column in velocity_columns)
            if row["QCflag"] not in (1, 2) or not all(
                finite_number(value) for value in (latitude, longitude, row["depth"], first, second)
            ):
                continue
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180) or not isinstance(row["time"], str) or not row["time"]:
                continue

            if radial:
                if not (-10 <= first <= 10 and 0 <= second <= 360):
                    continue
                # RDVA is signed away from the radar. DRVA is the outward bearing.
                velocity = first
                direction = (second + (180 if first < 0 else 0)) % 360 if first else None
                prefix = "Piran radial"
            else:
                velocity = math.hypot(first, second)
                direction = math.degrees(math.atan2(first, second)) % 360 if velocity else None
                prefix = "Northern Adriatic total"

            cell = f"{latitude:.6f},{longitude:.6f}"
            records.append({**row, "grid_cell_id": f"{prefix}:{cell}:{row['depth']:g}",
                            "cell_label": f"{prefix} {cell}", "velocity": velocity,
                            "direction": direction})
        return records
