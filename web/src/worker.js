let engine;
async function initialize() {
  const indexURL = new URL("./runtime/", self.location.href).href;
  const { loadPyodide } = await import(new URL("pyodide.mjs", indexURL));
  const py = await loadPyodide({ indexURL });
  await py.loadPackage(["numpy", "scipy"]);
  const response = await fetch(new URL("./engine.zip", self.location.href));
  if (!response.ok) throw new Error("Could not load the Pyfer engine.");
  py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: "/app" });
  py.runPython(
    'import sys; sys.path.insert(0, "/app")\nfrom browser_bridge import analyze, export_results\nimport json, tempfile, shutil',
  );
  return py;
}
self.onmessage = async ({ data }) => {
  let root;
  try {
    if (!engine) {
      self.postMessage({ status: "Loading WebAssembly…" });
      engine = await initialize();
    }
    self.postMessage({ status: "Running " + data.stage + "…" });
    root = engine.runPython("tempfile.mkdtemp()");
    for (const [name, bytes] of data.files) {
      if (
        !name ||
        /[\\:\x00]/.test(name) ||
        name.split("/").some((x) => !x || x === "." || x === "..")
      )
        throw new Error("Invalid project filename.");
      const path = root + "/" + name;
      engine.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
      engine.FS.writeFile(path, bytes);
    }
    engine.globals.set("root", root);
    engine.globals.set(
      "job",
      JSON.stringify({
        case: data.case,
        stage: data.stage,
        reference: data.reference,
      }),
    );
    const view = JSON.parse(
      await engine.runPythonAsync(
        'job_data=json.loads(job)\nanalyze(root, job_data["case"], job_data["stage"], job_data["reference"])',
      ),
    );
    engine.runPython('export_results(root, "/tmp/pyfer-export.zip")');
    const zip = engine.FS.readFile("/tmp/pyfer-export.zip");
    self.postMessage({ view, zip }, [zip.buffer]);
  } catch (error) {
    self.postMessage({
      error: String(error.message || error)
        .split("\n")
        .filter(Boolean)
        .at(-1),
    });
  } finally {
    if (root) {
      engine.globals.set("root", root);
      engine.runPython(
        'shutil.rmtree(root, ignore_errors=True)\nfrom pathlib import Path\nPath("/tmp/pyfer-export.zip").unlink(missing_ok=True)',
      );
    }
  }
};
