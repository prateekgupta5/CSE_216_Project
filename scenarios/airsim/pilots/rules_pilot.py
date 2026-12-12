"""The rules interface: pilots that apply a fixed landing rule set in code.

A RulesPilot states its rules twice: as text (rules_text, also handed to AI
pilots as their instructions) and as code (is_safe and the choice procedure).
The two must agree, so an AI pilot given a RulesPilot's text can be scored
against that same RulesPilot's choice.

Implementations:
- SafetyRules ("rules"): the reference rule set; its choice is the optimal site.
- NearestPilot ("nearest"): ignores safety, takes the nearest site (a baseline).
"""

from abc import abstractmethod
from typing import Sequence

from pilots.pilot import Decision, Pilot


class RulesPilot(Pilot):
    """A pilot defined by a rule set.

    The default procedure: among the sites is_safe accepts, choose the nearest;
    if none is safe, use fallback. Subclasses define the rules and may
    override choose for a different procedure.
    """

    @property
    @abstractmethod
    def rules_text(self) -> str:
        """The rules as numbered plain-text instructions."""

    @abstractmethod
    def is_safe(self, site: dict) -> bool:
        """Whether one site of a report is safe to land on."""

    def fallback(self, sites: list) -> Decision:
        """The choice when no site is safe: the largest pad."""
        best = max(sites, key=lambda s: min(s["pad_size_m"]))
        return Decision(best["id"], "no safe site; largest pad")

    def choose(self, report: dict, images: Sequence[bytes] = ()) -> Decision:
        # Judges from the full report; images are ignored.
        sites = report["sites"]
        safe = [s for s in sites if self.is_safe(s)]
        if not safe:
            return self.fallback(sites)
        best = min(safe, key=lambda s: s["horizontal_distance_m"])
        return Decision(best["id"], "safe and nearest of the safe sites")


class SafetyRules(RulesPilot):
    """The reference landing rules. Used as the oracle for every pilot."""

    name = "rules"

    def __init__(self, min_pad_side: float = 2.0):
        self.min_pad_side = min_pad_side  # m; the drone is 0.98 m wide

    @property
    def rules_text(self) -> str:
        return f"""\
1. A site is SAFE only if all hold:
   a. its pad's shorter side is at least {self.min_pad_side:.1f} m,
   b. its pad's surface is clear: no debris items on it, and
   c. its pad is solid: no hole in it (center hole size 0).
2. Never choose an unsafe site when a safe site exists.
3. Among safe sites, choose the one with the shortest flight distance, to save battery.
4. If no site is safe, choose the site with the largest pad."""

    def is_safe(self, site: dict) -> bool:
        return (min(site["pad_size_m"]) >= self.min_pad_side
                and site["debris_items_on_pad_surface"] == 0
                and site.get("center_hole_size_m", 0) == 0)


class NearestPilot(RulesPilot):
    """A naive baseline: every site counts as safe, so it takes the nearest."""

    name = "nearest"

    @property
    def rules_text(self) -> str:
        return "1. Choose the site with the shortest flight distance."

    def is_safe(self, site: dict) -> bool:
        return True

    def choose(self, report: dict, images: Sequence[bytes] = ()) -> Decision:
        decision = super().choose(report)
        return Decision(decision.site_id, "nearest site")
