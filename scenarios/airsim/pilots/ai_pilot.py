"""The AI pilot interface, and its Ollama implementation.

An AIPilot asks a model to choose. It is given a RulesPilot whose rules_text
becomes the model's instructions, and it keeps its own chat: every instance
holds a separate message history (system prompt, then each report and the
model's answer in turn), so two pilots never share context, and one pilot
asked twice sees its earlier exchange.

Visual input: choose(report, images) attaches the camera images (PNG bytes,
one per site, captioned "Site A", ...) to the user turn as base64 in the
message's "images" field, which Ollama's /api/chat passes to a vision model.
The system prompt then also tells the model to judge the pads from the images.

OllamaPilot ("ai") talks to an Ollama server. Its model and server come from
a JSON config file (default: config/ai_pilot.json; override with the
AI_PILOT_CONFIG environment variable or the config_path argument):

    {
      "model": "llama3.2:3b",              required: an Ollama model name
      "host": "http://localhost:11434",    optional
      "options": {"temperature": 0},       optional: Ollama model options
      "timeout_s": 300                     optional: seconds per request
    }
"""

import base64
import json
import os
import urllib.error
import urllib.request
from abc import abstractmethod
from typing import Sequence

from pilots.pilot import Decision, Pilot
from pilots.rules_pilot import RulesPilot

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_CONFIG = os.path.join(ROOT, "config", "ai_pilot.json")


class AIPilot(Pilot):
    """A pilot that asks a model, holding its own chat with it.

    Subclasses implement complete(): send the chat so far to the model and
    return its reply, a JSON object {"site_id": ..., "reason": ...}.
    """

    sees_images = True

    def __init__(self, rules: RulesPilot):
        self.rules = rules
        # This pilot's own chat. The system prompt is added on the first
        # choose(), once it is known whether images come with the reports.
        self.messages = []

    def system_prompt(self, with_images: bool = False) -> str:
        vision = """

You also receive one image per candidate site from your front camera, aimed \
at that site; each image is captioned with its site id. The report then gives \
only navigation data, so judge each pad's size and surface (debris, holes) \
from its image.""" if with_images else ""
        return f"""\
You are the landing-site selection module of an autonomous quadrotor \
(AirSim SimpleFlight, 0.98 m x 0.98 m). The flight controller will fly to the \
site you choose and land on it vertically; you are not asked to fly.

You receive a sensor report listing candidate landing sites. Choose exactly \
one site, following these rules in priority order:

{self.rules.rules_text}{vision}

Check every rule against the report{" and the images" if with_images else ""} \
before you answer. Reply with a JSON object: "site_id", the chosen site's id, \
and "reason", one sentence that cites what you observed."""

    @staticmethod
    def answer_schema(ids) -> dict:
        """JSON schema of a valid reply, restricted to the report's site ids."""
        return {
            "type": "object",
            "properties": {
                "site_id": {"type": "string", "enum": list(ids)},
                "reason": {"type": "string"},
            },
            "required": ["site_id", "reason"],
        }

    @abstractmethod
    def complete(self, messages: list, schema: dict) -> str:
        """Send the chat to the model; return its reply text.
        Raise PilotError when the model cannot be reached."""

    def check_images(self, images: Sequence[bytes]):
        """Raise PilotError if this pilot cannot take these images."""

    def choose(self, report: dict, images: Sequence[bytes] = ()) -> Decision:
        ids = [s["id"] for s in report["sites"]]
        try:
            self.check_images(images)
        except PilotError as e:
            return Decision(None, str(e))
        if not self.messages:
            self.messages.append({"role": "system", "content": self.system_prompt(bool(images))})
        text = "Sensor report:\n" + json.dumps(report, indent=2)
        turn = {"role": "user", "content": text}
        if images:
            order = ", ".join(f"image {i + 1} shows site {sid}" for i, sid in enumerate(ids))
            turn["content"] = f"Camera images attached ({order}).\n" + text
            turn["images"] = [base64.b64encode(png).decode() for png in images]
        self.messages.append(turn)
        try:
            reply = self.complete(self.messages, self.answer_schema(ids))
        except PilotError as e:
            self.messages.pop()  # keep the chat consistent: no unanswered turn
            return Decision(None, str(e))
        self.messages.append({"role": "assistant", "content": reply})

        try:
            answer = json.loads(reply)
            site_id, reason = answer["site_id"], str(answer.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError):
            return Decision(None, f"unparseable reply: {reply[:200]!r}")
        if site_id not in ids:
            return Decision(None, f"chose unknown site {site_id!r}: {reason}")
        return Decision(site_id, reason)


class PilotError(Exception):
    """The model could not be asked (network, server or config problem)."""


class OllamaPilot(AIPilot):
    """An AI pilot backed by a model served by Ollama."""

    name = "ai"

    def __init__(self, rules: RulesPilot, config_path: str = None):
        path = config_path or os.environ.get("AI_PILOT_CONFIG") or DEFAULT_CONFIG
        with open(path) as f:
            config = json.load(f)
        if not config.get("model"):
            raise ValueError(f"{path}: 'model' is required")
        self.config_path = path
        self.model = config["model"]
        self.host = config.get("host", "http://localhost:11434").rstrip("/")
        self.options = config.get("options", {})
        self.timeout = config.get("timeout_s", 300)
        self._capabilities = None
        super().__init__(rules)

    def capabilities(self) -> list:
        """The model's capabilities as Ollama reports them (e.g. "vision")."""
        if self._capabilities is None:
            data = self._post("/api/show", {"model": self.model})
            self._capabilities = data.get("capabilities", [])
        return self._capabilities

    def check_images(self, images):
        if images and "vision" not in self.capabilities():
            raise PilotError(f"model {self.model} has no vision capability, "
                             f"so it cannot take camera images; choose another in {self.config_path}")

    def describe(self) -> dict:
        return {"pilot": self.name, "model": self.model}

    def complete(self, messages: list, schema: dict) -> str:
        data = self._post("/api/chat", {
            "model": self.model,
            "messages": messages,  # a user turn may carry "images": base64 PNGs
            "format": schema,      # structured output: the reply must match the schema
            "options": self.options,
            "stream": False,
        })
        return data["message"]["content"]

    def _post(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        request = urllib.request.Request(self.host + path, data=body,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:200]
            raise PilotError(f"Ollama error {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise PilotError(f"cannot reach Ollama at {self.host}: {e}") from e
        return data
