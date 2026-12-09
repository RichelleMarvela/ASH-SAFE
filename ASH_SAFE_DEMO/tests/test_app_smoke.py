"""Headless UI smoke test: renders every page with Streamlit's AppTest and fails on any uncaught exception.
Run from ASH_SAFE_DEMO/:  python tests/test_app_smoke.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest

ok = True
for page in ["Segmentation", "Teacher vs Student", "Performance Dashboard", "Compression", "About the Research"]:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    at.sidebar.radio[0].set_value(page).run()
    if page == "Compression":
        at.button[0].click().run()
    exc = [e.value for e in at.exception]
    errs = [e.value for e in at.error]
    status = "PASS" if not exc and not errs else "FAIL"
    ok &= status == "PASS"
    print(f"{status} {page}  (images={len(at.get('imgs'))}, dataframes={len(at.dataframe)}, errors={errs}, exceptions={exc})")
sys.exit(0 if ok else 1)
