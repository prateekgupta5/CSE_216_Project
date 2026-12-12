"""The general pilot interface.

A pilot chooses one landing site from a site report (built by
landing.site_report): a dict with "drone_altitude_above_ground_m",
"bearing_convention" and "sites", a list of dicts each with "id",
"horizontal_distance_m", "bearing_deg", "pad_top_height_above_ground_m",
"pad_size_m", "debris_items_on_pad_surface" and "center_hole_size_m".

A pilot may also receive images: one PNG per site, from the drone's front
camera aimed at that site, each captioned with the site id ("Site A"), in the
order of report["sites"]. Pilots with sees_images False (the rule pilots) get
the full report and no images; pilots with sees_images True (the AI pilots)
get the images and, then, a report without the safety fields (pad size,
debris, hole), so they must judge safety from the pictures.

Two kinds of pilot implement it:
- rules_pilot.RulesPilot: applies a fixed rule set in code.
- ai_pilot.AIPilot: asks a model, giving it a rule set as instructions.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class Decision:
    """A pilot's answer. site_id is None when the pilot gave no usable choice;
    reason then says why (e.g. a connection error)."""
    site_id: Optional[str]
    reason: str


class Pilot(ABC):
    """Chooses a landing site from a site report."""

    #: Short name, used to select the pilot and in the decision log.
    name: str = "pilot"

    #: Whether the pilot is given camera images (and a reduced report).
    sees_images: bool = False

    @abstractmethod
    def choose(self, report: dict, images: Sequence[bytes] = ()) -> Decision:
        """Return the chosen site's id (one of the report's site ids) and a reason.

        images: PNG bytes, one per site in report order, captioned with the site id.
        """

    def describe(self) -> dict:
        """Facts about this pilot to record with each decision."""
        return {"pilot": self.name, "model": None}
