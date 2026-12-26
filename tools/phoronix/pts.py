"""Isolated, offline Phoronix CLI integration for local measurements and reports."""
import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

from workloads import WORKLOADS, selected


HERE = Path(__file__).resolve().parent
PROFILE = "local/clumsy-tensor-1.0.0"
SUITE = "local/clumsy-gpu-1.0.0"


def element(parent, tag, **fields):
    node = ET.SubElement(parent, tag)
    for name, text in fields.items():
        ET.SubElement(node, name).text = str(text)
    return node


def invoke(pts, home, *args, **extra):
    config = ET.Element("PhoronixTestSuite")
    options = element(config, "Options")
    element(options, "Networking", NoNetworkCommunication="TRUE", NoInternetCommunication="TRUE")
    element(options, "OpenBenchmarking", AnonymousUsageReporting="FALSE", AllowResultUploadsToOpenBenchmarking="FALSE")
    element(options, "Installation", EnvironmentDirectory=f"{home}/installed/", CacheDirectory=f"{home}/cache/")
    element(options, "Testing", ResultsDirectory=f"{home}/results/", SaveSystemLogs="FALSE",
            AlwaysUploadResultsToOpenBenchmarking="FALSE", SleepTimeBetweenTests=0)
    element(options, "BatchMode", Configured="TRUE", SaveResults="TRUE", OpenBrowser="FALSE", UploadResults="FALSE",
            PromptForTestIdentifier="FALSE", PromptForTestDescription="FALSE", PromptSaveName="FALSE")
    ET.ElementTree(config).write(home / "user-config.xml")
    env = dict(os.environ, HOME=str(home), TMPDIR=str(home), PTS_USER_PATH_OVERRIDE=f"{home}/",
               PTS_IGNORE_MODULES="1", NO_EXTERNAL_DEPENDENCIES="1", FORCE_TIMES_TO_RUN="1", **extra)
    subprocess.run([pts, *args], env=env, check=True, stdin=subprocess.DEVNULL)


def parsers(job):
    # A single profile invocation owns the entire card, not one lock per bar.
    root = ET.Element("PhoronixTestSuite")
    for impl in job["plan"]["variants"]:
        for case in selected(WORKLOADS[job["workload"]], impl):
            name = f"{impl}-{case.key}"
            element(root, "ResultsParser", OutputTemplate=f"{name}: #_RESULT_#", LineHint=f"{name}:",
                    ResultPrecision=3, AppendToArgumentsDescription=name)
    return ET.ElementTree(root)


def values(rows):
    return {f"{r['implementation']}-{r['case']}": f"{r['event_us']:.3f}" for r in rows}


def record(rows, log):
    log.write_text("".join(f"{key}: {value}\n" for key, value in values(rows).items()))


def verify(xml, rows):
    # PTS may return zero even if the profile or one of its parsers failed.
    expected = values(rows)
    results = ET.parse(xml).findall("Result")
    if len(results) != len(rows) or not results:
        raise ValueError(f"PTS parsed {len(results)} of {len(rows)} results in {xml}")
    for result in results:
        name = result.findtext("Description").split()[-1]
        entries = result.findall("Data/Entry")
        if (len(entries) != 1 or name not in expected
                or float(entries[0].findtext("Value")) != float(expected.pop(name))):
            raise ValueError(f"unexpected PTS measurement: {ET.tostring(result, encoding='unicode')}")


def execute(pts, job, folder, dest):
    descriptor = folder / f"{dest.stem}.job"
    descriptor.write_text(json.dumps(dict(job, destination=str(dest))))
    saved = dest.parent / "pts" / dest.stem
    saved.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        home = Path(tmp).resolve()
        for directory in ("test-profiles", "test-suites"):
            shutil.copytree(HERE / directory, home / directory)
        parsers(job).write(home / "test-profiles" / PROFILE / "results-definition.xml", encoding="utf-8")
        try:
            # PTS changes HOME again for the profile. Keep the caller's user
            # packages visible to both Python interpreters, not its PTS settings.
            invoke(pts, home, "batch-benchmark", SUITE, CLUMSY_CHECKOUT=str(HERE.parents[1]),
                   PYTHONUSERBASE=site.getuserbase(), CLUMSY_PYTHON=sys.executable,
                   CLUMSY_PTS_JOB=str(descriptor), TEST_RESULTS_NAME=dest.stem,
                   TEST_RESULTS_IDENTIFIER=dest.stem, TEST_RESULTS_DESCRIPTION="Clumsy GPU event medians")
        finally:
            log = Path(f"{descriptor}.log")
            if log.exists():
                print(log.read_text(), flush=True)
                log.replace(saved / "runner.log")
        files = list((home / "results").glob("*/composite.xml"))
        if len(files) != 1 or not dest.is_file():
            raise RuntimeError(f"PTS did not complete {dest.stem}; check console and {saved}")
        xml = files[0].replace(saved / "composite.xml")
        verify(xml, json.loads(dest.read_text())["rows"])
