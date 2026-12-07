#!/usr/bin/env bash
# Run once from the repository root: bash reorganise.sh
set -euo pipefail

mv_() { git mv "$1" "$2" 2>/dev/null || mv "$1" "$2"; }

mkdir -p qwop_custom scripts tests

mv_ qwop_wrapper.py qwop_custom/wrapper.py
mv_ qwop_mods.js qwop_custom/qwop_mods.js
for f in install_mods check_mods demo_cramp train show; do
    [ -f "$f.py" ] && mv_ "$f.py" "scripts/$f.py"
done

echo 'from .wrapper import QWOPCustomWrapper

__all__ = ["QWOPCustomWrapper"]' > qwop_custom/__init__.py
: > scripts/__init__.py

# scripts now import from the package and find the JS file inside it
sed -i 's/^from qwop_wrapper import/from qwop_custom import/' scripts/*.py
sed -i 's|Path(__file__).parent / "qwop_mods.js"|Path(__file__).resolve().parents[1] / "qwop_custom" / "qwop_mods.js"|' scripts/install_mods.py
grep -q 'qwop_custom" / "qwop_mods.js' scripts/install_mods.py || { echo "install_mods.py: path edit failed"; exit 1; }

# let pytest find the package
grep -q 'tool.pytest.ini_options' pyproject.toml || printf '\n[tool.pytest.ini_options]\npythonpath = ["."]\ntestpaths = ["tests"]\n' >> pyproject.toml

echo
echo "Done. Left untouched, please review: main.py smoke_test.py test.py requirements.txt"
