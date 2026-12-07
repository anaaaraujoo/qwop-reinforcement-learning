"""Copy qwop_mods.js into the installed qwop-gym game. Safe to run repeatedly."""
import shutil
from pathlib import Path

import qwop_gym

game = Path(qwop_gym.__file__).parent / "envs" / "v1" / "game"
shutil.copy(Path(__file__).resolve().parents[1] / "qwop_custom" / "qwop_mods.js", game / "qwop_mods.js")

html = game / "QWOP.html"
text = html.read_text()
anchor = '<script type="text/javascript" src="./extensions.js"></script>'
tag = '<script type="text/javascript" src="./qwop_mods.js"></script>'
if tag not in text:
    if anchor not in text:
        raise SystemExit(f"Could not find the extensions.js tag in {html}")
    # unlink first: uv may hard-link installed files to its shared cache
    html.unlink()
    html.write_text(text.replace(anchor, f"{anchor}\n        {tag}"))
print(f"Mods installed in {game}")
