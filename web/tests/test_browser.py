"""Run the built workbench under a repository path and compare WASM to native Pyfer."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pyfer import run

DIST = ROOT / "web" / "dist"
URL = "http://localhost:49118/example-repo/"
TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".txt": "text/plain",
}


class Workbench(unittest.TestCase):
    def compare_export(self, archive, steps, json_keys=None):
        """Re-run the exported inputs with the unchanged CPython API."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = json.loads(archive.read("case.json"))
            output = cfg.get("results", "results") + "/"
            for file in archive.namelist():
                if not file.startswith(output):
                    archive.extract(file, root)
            for step in steps:
                for path in run(step, root / "case.json"):
                    member = path.relative_to(root).as_posix()
                    with self.subTest(stage=step, member=member):
                        if path.suffix == ".txt":
                            with archive.open(member) as exported:
                                wasm = np.loadtxt(exported, skiprows=1)
                            native = np.loadtxt(path, skiprows=1)
                            np.testing.assert_allclose(
                                wasm, native, rtol=2e-6, atol=1e-7
                            )
                        else:
                            wasm = json.loads(archive.read(member))
                            native = json.loads(path.read_text())
                            for field in json_keys[step]:
                                x, y = wasm[field], native[field]
                                if isinstance(y, dict):
                                    self.assertEqual(x.keys(), y.keys())
                                    x, y = [x[k] for k in y], list(y.values())
                                np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6)

    def run_case(self, page):
        page.get_by_role("button", name="Run analysis").click()
        expect(page.locator("#run")).to_have_text("Run analysis", timeout=120000)
        self.assertTrue(
            page.locator("#fault").is_hidden(), page.locator("#fault").text_content()
        )
        expect(page.locator("#result-state")).to_have_text("Computed locally")

    def exported(self, page):
        with page.expect_download() as download:
            page.get_by_role("button", name="Export results").click()
        return ZipFile(download.value.path())

    def import_files(self, page, files):
        page.get_by_role("button", name="Import case").click()
        page.get_by_label("Case and data files").set_input_files(files)
        page.get_by_role("button", name="Open case", exact=True).click()
        expect(page.locator("#subtitle")).to_contain_text("Imported project")

    def test_workbench(self):
        catalog = {c["id"]: c for c in json.loads((DIST / "catalog.json").read_text())}
        with sync_playwright() as playwright:
            options = (
                {"executable_path": os.environ["CHROMIUM_BIN"]}
                if os.getenv("CHROMIUM_BIN")
                else {}
            )
            browser = playwright.chromium.launch(**options)
            ctx = browser.new_context(
                viewport={"width": 1440, "height": 960}, accept_downloads=True
            )
            unexpected = []

            def assets(route):
                url = route.request.url
                if not url.startswith(URL):
                    unexpected.append(url)
                    return route.abort()
                path = DIST / (url.removeprefix(URL) or "index.html")
                if not path.is_file():
                    unexpected.append(url)
                    return route.fulfill(status=404, body="Not found")
                route.fulfill(
                    path=path,
                    content_type=TYPES.get(path.suffix, "application/octet-stream"),
                )

            ctx.route("**/*", assets)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(URL)
            expect(page.locator("#subtitle")).to_contain_text("NASA short sweep")
            if os.getenv("PYFER_UI_SCREENSHOT"):
                page.screenshot(path=os.environ["PYFER_UI_SCREENSHOT"], full_page=True)

            page.get_by_role("button", name="Coherence", exact=True).click()
            page.get_by_role("button", name="Data table").click()
            expect(
                page.get_by_role("columnheader", name="Frequency (rad/s)")
            ).to_be_visible()
            page.get_by_label("Frequency units").select_option("Hz")
            expect(
                page.get_by_role("columnheader", name="Frequency (Hz)")
            ).to_be_visible()
            with page.expect_download() as csv_file:
                page.get_by_role("button", name="CSV", exact=True).click()
            csv = np.genfromtxt(csv_file.value.path(), delimiter=",", skip_header=1)
            self.assertEqual(csv.shape, (361, 6))
            self.assertAlmostEqual(csv[0, 0], 1 / (2 * np.pi))
            page.get_by_role("button", name="Bode plot").click()
            self.run_case(page)
            with self.exported(page) as archive:
                self.compare_export(archive, ["FRESPID"])

            page.get_by_role("button", name="XV-15 hover yaw").click()
            expect(page.locator("#subtitle")).to_contain_text("XV-15 hover yaw")
            page.locator("#stage").select_option("VERIFY")
            self.run_case(page)
            expect(page.locator("#chart-title")).to_have_text("Time response")
            with self.exported(page) as archive:
                self.compare_export(
                    archive,
                    ["NAVFIT", "VERIFY"],
                    {
                        "NAVFIT": ["numerator", "denominator", "delay"],
                        "VERIFY": ["prediction", "measured", "rmse", "jrms", "tic"],
                    },
                )
            page.get_by_role("button", name="Run history").click()
            expect(page.locator("#history")).to_contain_text("NAVFIT → VERIFY")

            with tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                case = folder / "case.json"
                case.write_text(json.dumps(catalog["heave"]["case"]))
                self.import_files(page, [case, DIST / "cases/heave/flight.csv"])
                expect(page.get_by_label("Coherence weighting")).to_be_checked()
                self.run_case(page)
                expect(page.locator("#detail")).to_contain_text("Zcol")
                with self.exported(page) as archive:
                    self.compare_export(
                        archive, ["DERIVID"], {"DERIVID": ["parameters", "cost"]}
                    )

                # Exercise a project folder, a generated COM response, and a nondefault results directory.
                cfg = catalog["roll"]["case"]
                cfg["results"] = "computed"
                cfg["composite_source"] = "MIS"
                cfg["navfit"] = {
                    "response": "results/XVROLL_COM_AB000_NAIL_P.txt",
                    "numerator": [1],
                    "denominator": [1, 0.2],
                    "fit_delay": False,
                }
                records = folder / "records"
                records.mkdir()
                shutil.copy2(DIST / "cases/roll/roll_sweep.ct", records)
                cfg["records"][0]["path"] = "records/roll_sweep.ct"
                case.write_text(json.dumps(cfg))
                page.get_by_role("button", name="Import case").click()
                page.locator("input[webkitdirectory]").set_input_files(folder)
                page.get_by_role("button", name="Open case", exact=True).click()
                page.locator("#stage").select_option("NAVFIT")
                self.run_case(page)
                expect(page.locator("#notice")).to_contain_text(
                    "FRESPID → MISOSA → COMPOSITE → NAVFIT"
                )
                with self.exported(page) as archive:
                    self.compare_export(
                        archive,
                        ["FRESPID", "MISOSA", "COMPOSITE", "NAVFIT"],
                        {"NAVFIT": ["numerator", "denominator", "delay"]},
                    )

            # A user with only a measurement record can build and run a case without JSON.
            page.get_by_role("button", name="Import case").click()
            page.get_by_label("Case and data files").set_input_files(
                DIST / "cases/nasa/short.ct"
            )
            expect(page.get_by_label("Input channel")).to_have_value("ETA")
            expect(page.get_by_label("Output channel")).to_have_value("Q")
            page.get_by_role("button", name="Open case", exact=True).click()
            self.run_case(page)
            with self.exported(page) as archive:
                self.compare_export(archive, ["FRESPID"])
            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.locator("#menu")).to_be_visible()
            self.assertTrue(
                page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
            )
            page.get_by_role("button", name="Toggle navigation").click()
            page.get_by_role("button", name="Case files", exact=True).click()
            expect(page.locator("#files")).to_contain_text("short.ct")
            self.assertEqual(unexpected, [])
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
