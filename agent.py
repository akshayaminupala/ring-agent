"""The model designs a ring, the checker says what's wrong, the model fixes it. Repeat.

    python agent.py "a delicate size 6 engagement ring with a 1.5 ct stone"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import requests

from checker import check

MAX_ROUNDS = 6
MINIMIZE_ROUNDS = 8
MINIMIZE_MSG = ("This design passes. The customer wants it as delicate and minimal as possible. "
                "Reduce metal weight and visible thickness further while staying castable.")
RUN_DIR = Path(__file__).parent / "run"


def load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    # env remderer
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip("'\""))


load_dotenv()

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1")

SYSTEM_PROMPT = """You are a senior jewelry CAD engineer who prepares rings for lost-wax casting.
You turn a customer's request into ring parameters, and when the casting checker reports
problems you revise the design until it can be cast, while staying as close as possible to
what the customer asked for (style, size, stone, metal, look).

Parameters (all lengths in millimetres):
  us_size            number, 3-13 (US ring size; sets the inner diameter)
  band_width_mm      number, width of the band across the finger
  band_thickness_mm  number, radial thickness of the band (nominal wall)
  profile            "flat" | "comfort" | "half_round"
                       flat = rectangular, wall = band_thickness_mm everywhere
                       comfort = domed inside; edge wall = 65% of band_thickness_mm
                       half_round = domed outside; edge lip = 25% of band_thickness_mm
  stone_ct           number, carat weight of a round brilliant centre stone
  prong_count        4 or 6
  prong_diameter_mm  number
  head_height_mm     number, height from the top of the band to the stone's girdle
  metal              "14k_yellow" | "18k_yellow" | "18k_white" | "platinum" | "silver"

Reply with ONLY a JSON object, no markdown, no other text:
{"params": {<all nine parameters>}, "note": "<two to four sentences for the customer>"}

When you get checker feedback, fix every "fail" issue and change as little else as possible.
Never change us_size, stone_ct or metal unless the customer's request allows it.
"warn" issues do not block casting. Fix them when it costs the customer little; if the customer
asked for something thin, delicate or minimal, prefer leaving a warning to adding metal.

The note is read by the customer, so it must be accurate:
- Say what you chose or changed and why.
- If their wish (e.g. "as thin as possible") forced a compromise, name the rule that limits it
  with the actual numbers, e.g. "the 2 ct stone needs a stiffer shank".
- If a different choice they didn't ask for (another profile, metal, or a smaller stone) would
  get closer to their wish, say what it is and roughly what it would give, but don't apply it.
- Never call a design "the minimum" or "as thin as possible" unless the checker's numbers show
  it sits at a limit."""


class AnthropicClient:
    name = f"anthropic:{ANTHROPIC_MODEL}"

    def __init__(self, key: str):
        self.key = key

    def __call__(self, messages: list[dict]) -> tuple[str, list]:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.key,
                "anthropic-version": "2026-10-21",
                # if the request gets refused, let the API retry it on another model
                "anthropic-beta": "server-side-fallback-2026-07-01",
                "content-type": "application/json",
            },
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": 16000,
                "system": SYSTEM_PROMPT,
                "messages": messages,
                "output_config": {"effort": "medium"},
                "fallbacks": "default",
            },
            timeout=600,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Anthropic API {r.status_code}: {r.text[:500]}")
        data = r.json()
        if data.get("stop_reason") == "refusal":
            raise RuntimeError(f"Model refused: {data.get('stop_details')}")
        text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        # send back the whole reply next turn (thinking included), not just the text
        return text, data["content"]


class OpenAIClient:
    name = f"openai:{OPENAI_MODEL}"

    def __init__(self, key: str):
        self.key = key

    def __call__(self, messages: list[dict]) -> tuple[str, str]:
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}", "content-type": "application/json"},
            json={
                "model": OPENAI_MODEL,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                "response_format": {"type": "json_object"},
            },
            timeout=600,
        )
        if r.status_code != 200:
            raise RuntimeError(f"OpenAI API {r.status_code}: {r.text[:500]}")
        text = r.json()["choices"][0]["message"]["content"]
        return text, text


class FakeModel:
    # for --dry-run: one design that's way too thin, then a fixed one
    name = "dry-run:scripted"

    SCRIPT = [
        {"params": {"us_size": 6, "band_width_mm": 1.3, "band_thickness_mm": 0.6,
                    "profile": "half_round", "stone_ct": 1.5, "prong_count": 4,
                    "prong_diameter_mm": 0.6, "head_height_mm": 2.5, "metal": "18k_white"},
         "note": "Ultra-thin half-round knife-edge band to make the stone look huge."},
        {"params": {"us_size": 6, "band_width_mm": 2.0, "band_thickness_mm": 1.6,
                    "profile": "flat", "stone_ct": 1.5, "prong_count": 6,
                    "prong_diameter_mm": 0.9, "head_height_mm": 4.0, "metal": "18k_white"},
         "note": "Switched to a flat profile and thickened the wall and prongs to clear every limit."},
        # only reached in --minimize: one lighter design that passes, then one too thin
        {"params": {"us_size": 6, "band_width_mm": 1.8, "band_thickness_mm": 1.4,
                    "profile": "flat", "stone_ct": 1.5, "prong_count": 4,
                    "prong_diameter_mm": 0.85, "head_height_mm": 4.0, "metal": "18k_white"},
         "note": "Narrower, thinner band and four prongs instead of six."},
        {"params": {"us_size": 6, "band_width_mm": 1.6, "band_thickness_mm": 1.1,
                    "profile": "flat", "stone_ct": 1.5, "prong_count": 4,
                    "prong_diameter_mm": 0.8, "head_height_mm": 4.0, "metal": "18k_white"},
         "note": "Pushed the band thinner still."},
    ]

    def __init__(self):
        self.i = 0

    def __call__(self, messages):
        reply = json.dumps(self.SCRIPT[min(self.i, len(self.SCRIPT) - 1)])
        self.i += 1
        return reply, reply


def pick_client(dry_run: bool):
    if dry_run:
        return FakeModel()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicClient(os.environ["ANTHROPIC_API_KEY"])
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIClient(os.environ["OPENAI_API_KEY"])
    sys.exit("No API key: set ANTHROPIC_API_KEY or OPENAI_API_KEY, or use --dry-run.")


def parse_reply(text: str) -> dict:
    # models sometimes wrap the JSON in ``` or add a sentence, so dig it out
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def feedback_message(result: dict, round_no: int, ask: str = "Revise the design.") -> str:
    lines = [f"Casting check for round {round_no}: {'PASS' if result['passed'] else 'FAIL'}."]
    for i in result["issues"]:
        lines.append(f"- [{i['level'].upper()}] {i['text']}")
    m = result["metrics"]
    if m:
        lines.append(
            f"Measured: thinnest wall {m['min_wall_mm']} mm, band cross-section "
            f"{m['band_area_mm2']} mm^2, stone {m['stone_diameter_mm']} mm, "
            f"finger clearance {m['finger_clearance_mm']} mm, head ratio {m['head_ratio']}, "
            f"weight {m['weight_g']} g."
        )
    lines.append(f"{ask} Reply with only the JSON object.")
    return "\n".join(lines)


def print_round(rec: dict):
    status = "PASS" if rec["passed"] else "FAIL"
    p, m = rec["params"], rec["metrics"]
    print(f"\n=== Round {rec['round']}: {status} ===")
    print(f"  note   : {rec['note']}")
    if p:
        print(f"  params : size {p.get('us_size')}, {p.get('profile')} "
              f"{p.get('band_width_mm')}w x {p.get('band_thickness_mm')}t mm, "
              f"{p.get('stone_ct')} ct, {p.get('prong_count')} prongs @ "
              f"{p.get('prong_diameter_mm')} mm, head {p.get('head_height_mm')} mm, {p.get('metal')}")
    if m:
        print(f"  metrics: wall {m['min_wall_mm']} mm, clearance {m['finger_clearance_mm']} mm, "
              f"head ratio {m['head_ratio']}, {m['volume_mm3']} mm3, {m['weight_g']} g")
    for i in rec["issues"]:
        print(f"  [{i['level']}] {i['text']}")


def clear_outputs(out_dir: Path):
    # only remove files this script writes, in case --out points somewhere important
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in [out_dir / "results.json", *out_dir.glob("round_*.json")]:
        f.unlink(missing_ok=True)


def run(request: str, dry_run: bool = False, minimize: bool = False,
        out_dir: Path = RUN_DIR) -> dict:
    client = pick_client(dry_run)
    clear_outputs(out_dir)
    max_rounds = MINIMIZE_ROUNDS if minimize else MAX_ROUNDS

    results = {"request": request, "model": client.name, "minimize": minimize,
               "best_round": None, "rounds": []}
    messages = [{"role": "user", "content": f"Customer request: {request}"}]
    print(f"Request: {request}\nModel  : {client.name}" + ("\nMode   : minimize" if minimize else ""))

    best = None   # lightest passing round so far
    strikes = 0   # failed attempts in a row to beat it
    stop_reason = f"hit the {max_rounds}-round limit"

    for round_no in range(1, max_rounds + 1):
        text, assistant_content = client(messages)
        messages.append({"role": "assistant", "content": assistant_content})

        try:
            reply = parse_reply(text)
            params, note = reply.get("params", {}), reply.get("note", "")
            result = check(params)
        except (json.JSONDecodeError, AttributeError) as e:
            params, note = {}, f"(unparseable reply: {text[:200]!r})"
            result = {"passed": False, "metrics": {}, "mesh": None, "params": {},
                      "issues": [{"level": "fail", "text": f"Reply was not valid JSON ({e})."}]}

        mesh_file = None
        if result["mesh"] is not None:
            mesh_file = f"round_{round_no}.json"
            (out_dir / mesh_file).write_text(json.dumps(result["mesh"], separators=(",", ":")))

        rec = {"round": round_no, "params": result["params"] or params, "note": note,
               "issues": result["issues"], "metrics": result["metrics"],
               "passed": result["passed"], "mesh": mesh_file, "best": False}
        results["rounds"].append(rec)

        # Did this round beat the lightest passing design? Before anything has
        # passed we're just fixing problems, so misses don't count as strikes.
        weight = result["metrics"].get("weight_g")
        prev_best = best
        if result["passed"] and (best is None or weight < best["metrics"]["weight_g"] - 0.005):
            best, strikes = rec, 0
        elif best is not None:
            strikes += 1
        for r in results["rounds"]:
            r["best"] = r is best
        results["best_round"] = best["round"] if best else None

        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        print_round(rec)

        if best is not None and not minimize:
            stop_reason = "passed"
            break
        if strikes >= 2:
            stop_reason = "2 attempts in a row didn't produce a lighter passing design"
            break
        if round_no == max_rounds:
            break

        if not result["passed"]:
            ask = "Revise the design."
        else:
            ask = MINIMIZE_MSG
            if rec is not best:
                ask = (f"That passes but isn't lighter than the best so far "
                       f"(round {prev_best['round']}, {prev_best['metrics']['weight_g']} g). {ask}")
        messages.append({"role": "user", "content": feedback_message(result, round_no, ask)})

    if best:
        print(f"\nStopped: {stop_reason}. Best: round {best['round']}, "
              f"{best['metrics']['weight_g']} g. Output in {out_dir}/")
    else:
        print(f"\nStopped after {round_no} rounds without a castable design.")

    if minimize:
        print("\nround  weight_g  thinnest_wall_mm  result")
        for r in results["rounds"]:
            m = r["metrics"]
            print(f"{r['round']:>5}  {m.get('weight_g', '-'):>8}  {m.get('min_wall_mm', '-'):>16}  "
                  f"{'PASS' if r['passed'] else 'FAIL'}{'  <- best' if r['best'] else ''}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("request", help="customer request in plain English")
    ap.add_argument("--dry-run", action="store_true", help="use a scripted fake model (no API)")
    ap.add_argument("--minimize", action="store_true",
                    help="after a design passes, keep asking for a lighter one")
    ap.add_argument("--out", type=Path, default=RUN_DIR, help="output folder (default: run/)")
    args = ap.parse_args()
    run(args.request, dry_run=args.dry_run, minimize=args.minimize, out_dir=args.out)


if __name__ == "__main__":
    main()
