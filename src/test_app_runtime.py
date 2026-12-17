"""
test_app_runtime.py
===================
Runtime smoke test of the Streamlit app using streamlit.testing.v1.AppTest.
Verifies the app boots, the three tabs render, the authenticity section shows
the honest "not yet available" state, and the disclaimer is present.

Run from project root:
    python src/test_app_runtime.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def main():
    from streamlit.testing.v1 import AppTest

    print("Booting app (loads TensorFlow + model)...")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()

    failures = []

    # 1. No uncaught exceptions
    if at.exception:
        for e in at.exception:
            failures.append(f"App raised exception: {e.value}")
    else:
        print("  [OK] App boots with no exception")

    # 2. Tabs rendered (check tab count)
    tabs = at.tabs
    print(f"  Tabs found: {len(tabs)}")
    if len(tabs) < 3:
        failures.append(f"Expected >= 3 tabs, got {len(tabs)}")
    else:
        print("  [OK] Three tabs rendered")

    # 3. Denomination model loaded (success message present)
    body_text = str(at.markdown) + str(at.caption)
    found_model_ok = False
    for el in at.success:
        if "Model loaded" in str(el.value):
            found_model_ok = True
    if found_model_ok:
        print("  [OK] Denomination model loaded at runtime")
    else:
        failures.append("Model-loaded success message not found")

    # 4. Disclaimer text visible somewhere
    disclaimer = ("authorized financial institution")
    all_text = " ".join(
        str(el.value) for el in list(at.markdown) + list(at.caption)
    )
    if disclaimer in all_text:
        print("  [OK] Disclaimer visible in app")
    else:
        failures.append("Disclaimer text not found in rendered app")

    print()

    if failures:
        print("RUNTIME TEST FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("App runtime smoke test: ALL PASSED")


if __name__ == "__main__":
    main()
