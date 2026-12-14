#!/usr/bin/env python3
"""Merge CLUMSY_CONFIG_GENERATE fragments; create CSV and optional JSON5 once.
Only expanded consumers are described. Use a fresh collection directory for each
package/features/target scope; fragments from a failed build are partial.
"""
import argparse
import csv
import io
import json
from decimal import Decimal
from pathlib import Path


class CatalogNumber:
    """Export the validated JSON token; only compare values when merging entries."""
    def __init__(self, token):
        self.token = token

    def _value_key(self):
        # Compare coefficient × 10**power without expanding or bounding that power.
        mantissa, _, exponent = self.token.lower().partition("e")
        whole, _, fraction = mantissa.lstrip("-").partition(".")
        digits = (whole + fraction).lstrip("0")
        coefficient = digits.rstrip("0")
        if not coefficient:
            return None  # All spellings of zero compare equal.
        # Decimal reads the exponent's digits as an integer, not as a scale.
        power = int(Decimal(exponent or "0")) - len(fraction) + len(digits) - len(coefficient)
        return mantissa.startswith("-"), coefficient, power

    def __eq__(self, other):
        if not isinstance(other, CatalogNumber):
            return NotImplemented
        return self.token == other.token or self._value_key() == other._value_key()

    def __repr__(self):
        return self.token


def default_json(value):
    return value.token if isinstance(value, CatalogNumber) else json.dumps(value)


def collect(directory):
    descriptions = {}
    for fragment in sorted(directory.glob("entry-*.json")):
        description = json.loads(fragment.read_text(encoding="utf-8"),
                                 parse_int=CatalogNumber, parse_float=CatalogNumber)
        description.setdefault("fallbacks", [])
        description.setdefault("default_fallback", False)
        description.setdefault("description", "")
        path = description["path"]
        if path in descriptions:
            previous = descriptions[path]
            # Equivalent enum defaults and selectors share the enum's catalogue entry.
            if {description["kind"], previous["kind"]} == {"enum", "select"}:
                description["kind"] = previous["kind"] = "enum"
            if not description["description"]:
                description["description"] = previous["description"]
            elif not previous["description"]:
                previous["description"] = description["description"]
        if path in descriptions and descriptions[path] != description:
            raise ValueError(f"conflicting descriptions for {path!r}: "
                             f"{descriptions[path]} versus {description}")
        descriptions[path] = description
    if not descriptions:
        raise ValueError("no configuration fragments; compile with a fresh CLUMSY_CONFIG_GENERATE directory")
    return [descriptions[path] for path in sorted(descriptions)]


def template(descriptions):
    result = {}
    for description in descriptions:
        path = description["path"]
        segments = path.split(".")
        node = result
        for segment in segments[:-1]:
            node = node.setdefault(segment, {})
            if not isinstance(node, dict):
                raise ValueError(f"overlapping template paths at {path!r}")
        if segments[-1] in node:
            raise ValueError(f"overlapping template paths at {path!r}")
        node[segments[-1]] = (description["default"], description["default_fallback"], description["allowed"], description["kind"], description["fallbacks"], description["description"])

    def render(node, indent=0):
        lines = ["{"]
        prefix = " " * (indent + 2)
        for key, value in node.items():
            if isinstance(value, dict):
                body = render(value, indent + 2)
                lines.append(f"{prefix}{json.dumps(key)}: {body},")
            else:
                default, default_fallback, allowed, kind, fallbacks, description = value
                for line in description.splitlines():
                    lines.append(f"{prefix}///" + (" " + line if line else ""))
                if allowed is not None:
                    lines.append(f"{prefix}/// ANY_OF: [{', '.join(allowed)}]")
                if fallbacks:
                    lines.append(f"{prefix}/// FALLBACKS (in order): {', '.join(fallbacks)}")
                if default_fallback:
                    lines.append(f"{prefix}/// DEFAULT_FALLBACK: missing/null runs the consumer's Default arm.")
                elif default is None:
                    message = ("No source #[default]; null is a placeholder." if kind == "enum"
                               else "REQUIRED: configure this key or a fallback before compiling this consumer.")
                    lines.append(f"{prefix}/// {message}")
                lines.append(f"{prefix}// {json.dumps(key)}: {default_json(default)},")
        lines.append(" " * indent + "}")
        return "\n".join(lines)

    return render(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="fresh per-build fragment directory")
    parser.add_argument("--scope", required=True, help="package, features, target, and whether this build was partial")
    parser.add_argument("--csv", required=True, type=Path, help="new CSV destination (never overwritten)")
    parser.add_argument("--template", type=Path, help="optional new .json5 template with disabled settings and /// guidance")
    args = parser.parse_args()
    try:
        descriptions = collect(args.directory)
        text = io.StringIO(newline="")
        writer = csv.writer(text)
        writer.writerow(["scope", "path", "kind", "default", "default_fallback", "allowed", "fallbacks", "description"])
        for description in descriptions:
            writer.writerow([args.scope, description["path"], description["kind"],
                             default_json(description["default"]), json.dumps(description["default_fallback"]), json.dumps(description["allowed"]),
                             json.dumps(description["fallbacks"]), description["description"]])
        outputs = [(args.csv, text.getvalue())]
        if args.template is not None:
            outputs.append((args.template, template(descriptions)))
        if len({path.resolve() for path, _ in outputs}) != len(outputs):
            raise ValueError("CSV and template destinations must differ")
        for path, _ in outputs:
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        for path, content in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="") as output:
                output.write(content)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"export-config: {error}\n")
    print(f"Exported {len(descriptions)} settings ({args.scope})")


if __name__ == "__main__":
    main()
