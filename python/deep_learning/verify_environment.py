"""D0 verification runner for the isolated Windows environment."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/tables/deep_learning"


def run(exe, *args):
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return subprocess.check_output([str(exe), *map(str,args)], cwd=ROOT, env=env, text=True).strip()


def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv-dl").resolve():
        raise RuntimeError("Use the isolated .venv-dl interpreter")
    original = json.loads((OUT/"original_environment.json").read_text())
    original_exe = ROOT / ".venv/Scripts/python.exe"
    assert run(original_exe,"-m","pip","freeze","--all").splitlines() == original["pip_freeze"]
    for path, digest in original["sha256"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    checks = {name:run(exe,"-m","pip","check") for name,exe in
              [("original",original_exe),("dl",sys.executable)]}
    inventory = run(sys.executable,"-m","pip","freeze","--all").splitlines()
    pins = (ROOT/"requirements.txt").read_text().splitlines()
    assert set(pins).issubset(inventory)
    development = json.loads(run(sys.executable,HERE/"verify_development.py"))
    probes = [json.loads(run(sys.executable,HERE/"synthetic_smoke.py")) for _ in range(2)]
    comparable = [{k:v for k,v in probe.items() if k!="seconds"} for probe in probes]
    assert comparable[0] == comparable[1]
    assert not probes[0]["cuda_available"] and probes[0]["cuda_build"] is None
    manifest = dict(reference_commit=run("git","rev-parse","HEAD"),python=sys.version,
                    architecture=platform.machine(),abi=sysconfig.get_config_var("SOABI"),
                    python_tag=sys.implementation.cache_tag,platform=platform.platform(),
                    hardware=json.loads((OUT/"hardware.json").read_text(encoding="utf-8-sig")),
                    pip_check=checks,installed=inventory,development=development,smoke=probes,
                    seeds=[42,123,2026,31415,27182],smoke_seed=42,
                    historical_files_verified=len(original["sha256"]),
                    original_freeze_unchanged=True)
    (OUT/"d0_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
