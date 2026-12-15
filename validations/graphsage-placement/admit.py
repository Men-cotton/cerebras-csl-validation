"""Inventory the assigned appliance archive before launching its worker."""
import json
from pathlib import Path
from portable import compiled_inventory, admit_compiled_inventory

linked = compiled_inventory(Path("out").resolve())
Path("linked.json").write_text(json.dumps(linked, indent=2) + "\n")
admit_compiled_inventory(linked)
