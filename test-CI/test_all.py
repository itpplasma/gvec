import pytest
import os
import subprocess
import re
from pathlib import Path
import shutil

import numpy as np

import helpers

try:
    import xarray as xr
    import f90nml
    import gvec
except ImportError:
    pass


# === HELPER FUNCTIONS & FIXTURES === #


def discover_subdirs(path: Path | str = ".") -> list[str]:
    """
    Discover subdirectories in this module's directory for dynamic test detection.

    Ignores directories starting with `_` or `.`.

    Args:
        path (optional): Path to the directory to discover subdirectories in.\
            Defaults to the directory of this file.\
            Relative paths are relative to the directory of this file.

    Returns:
        list: A sorted list of subdirectory names.
    """
    # append relative path to the path of this file
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    assert path.is_dir()
    # list subdirectories except for those starting with `_` or `.`
    return sorted(
        [
            sd
            for sd in os.listdir(path)
            if (path / sd).is_dir() and not sd.startswith("_") and not sd.startswith(".")
        ]
    )


@pytest.fixture(scope="session", params=discover_subdirs("examples"))
def testcase(request):
    """
    Fixture to parametrize the `testcase`

    Discoveres subdirectories in `examples` and parametrizes the `testcase` fixture for each discovered subdirectory.
    Ensures testcase scope is session.
    """
    return request.param


@pytest.fixture(scope="session", params=["example", "shortrun", "debugrun"])
def testgroup(request) -> str:
    """available test group names, will be automatically marked"""
    return request.param


# === TESTS === #


@pytest.mark.run_stage
def test_run(
    runargs_prefix,
    binpath,
    testgroup,
    testcaserundir,
    testcase,
    dryrun,
    annotations,
    artifact_pages_path,
    util,
):
    """
    Test end2end GVEC runs with `{testgroup}/{testcase}/parameter.ini`

    Note: the `testgroup` fixture is contained in `testcaserundir`, but is given additionally to the test function
    for better readability and proper parameter ordering for the pytest nodeID.
    """
    args = runargs_prefix + [binpath / "gvec", "parameter.ini"]
    # find restart statefile
    if "_restart" in testcase:
        base_name, suffix = re.match(r"(.*)(_restart.*)", testcase).groups()  # remove sufix
        base_directory = testcaserundir / ".." / base_name
        if base_directory.exists():
            states = [
                sd for sd in os.listdir(base_directory) if "State" in sd and sd.endswith(".dat")
            ]
        if not dryrun:
            assert base_directory.exists(), "no base directory found for restart"
            assert len(states) > 0, (
                f"no statefile for restart found in base directory ../{base_name}"
            )
            laststatefile = sorted(states)[-1]
            (testcaserundir / laststatefile).symlink_to(
                os.path.relpath(base_directory / laststatefile, testcaserundir)
            )
            args.append(laststatefile)
        else:
            if base_directory.exists():
                if len(states) > 0:
                    laststatefile = sorted(states)[-1]
                else:
                    laststatefile = "STATEFILE???"
                args.append(laststatefile)
            else:
                args.append(base_directory / "???")
    # run gvec
    with util.chdir(testcaserundir):
        if dryrun:
            with open("dryrun-run.txt", "w") as file:
                file.write(f"DRYRUN: execute:\n {args} \n")
            return
        # run GVEC
        with open("stdout.txt", "w") as stdout:
            stdout.write(f"RUNNING: \n {args} \n")
        with open("stdout.txt", "a") as stdout, open("stderr.txt", "w") as stderr:
            subprocess.run(args, text=True, stdout=stdout, stderr=stderr)
        for filename in ["stdout", "stderr"]:
            if pages_rundir := os.environ.get("CASENAME"):
                pages_rundir = f"CIrun_{pages_rundir}"
            else:
                pages_rundir = "."
            annotations["gvec-output"].append(
                dict(
                    external_link=dict(
                        label=f"{testgroup}/{testcase}/{filename}",
                        url=f"{artifact_pages_path}/{pages_rundir}/{testgroup}/{testcase}/{filename}.txt",
                    )
                )
            )
        # check if GVEC was successful
        helpers.assert_empty_stderr(slurm="srun" in runargs_prefix)
        helpers.assert_stdout_finished(message="GVEC SUCESSFULLY FINISHED!")
        helpers.assert_stdout_no_NaN()
        helpers.assert_stdout_OpenMP_MPI()


@pytest.mark.run_stage
@pytest.mark.shortrun
def test_trace(runargs_prefix, binpath, rundir, dryrun):
    """
    The trace written with `GVEC_TRACE_DIR` holds W = W_mag + W_pres and the gradient -dW/dc,
    checked against a central difference of W in one free coefficient via two restarts.
    """
    if dryrun:
        pytest.skip("dry run")
    casedir = rundir / "shortrun" / "trace_harness"
    shutil.rmtree(casedir, ignore_errors=True)
    casedir.mkdir(parents=True)
    param = (Path(__file__).parent / "examples/analytic_gs_elliptok/parameter.ini").read_text()
    param = re.sub(r"(?im)^\s*maxiter\s*=.*$", "MaxIter = 2", param)
    (casedir / "parameter.ini").write_text(param)

    def run(args, tracedir):
        env = dict(os.environ, GVEC_TRACE_DIR=str(casedir / tracedir))
        subprocess.run(
            runargs_prefix + [binpath / "gvec"] + args,
            cwd=casedir,
            env=env,
            check=True,
            capture_output=True,
        )
        rows = np.loadtxt(casedir / tracedir / "iterations.txt", ndmin=2)
        return rows

    rows = run(["parameter.ini"], "trace")
    assert rows.shape[0] == 3 and list(rows[:, 0]) == [0, 1, 2]
    np.testing.assert_allclose(rows[:, 2], rows[:, 3] + rows[:, 4], rtol=1e-12)
    for name in [
        "meta",
        "profiles",
        "basis_s_X1",
        "basis_f_LA",
        "bc_X2",
        "state_init",
        "state_final",
        "grad_0000",
        "grad_final",
        "metric_0001",
        "result",
    ]:
        assert (casedir / "trace" / f"{name}.txt").is_file(), name

    # interior coefficient of X1, mode m=1, away from the axis and edge constraints
    var, m, ibase, h = "X1", 1, 8, 1.0e-5
    grad = np.loadtxt(casedir / "trace" / "grad_0000.txt", dtype=str)
    row = grad[(grad[:, 0] == var) & (grad[:, 1] == str(ibase)) & (grad[:, 3] == str(m))]
    raw = float(row[0, 5])
    param = re.sub(r"(?im)^\s*maxiter\s*=.*$", "MaxIter = 0", param)
    param = re.sub(r"(?im)^\s*init_LA\s*=.*$", "init_LA = F", param)
    (casedir / "parameter.ini").write_text(param)
    state = [f for f in os.listdir(casedir) if f.endswith("_00000000.dat")][0]
    lines = (casedir / state).read_text().split("\n")
    W = []
    for sign in [1, -1]:
        out, inside = list(lines), False
        for i, line in enumerate(out):
            if line.startswith("##"):
                inside = line.startswith(f"## {var}:")
            elif inside and line.strip():
                vals = [v.strip() for v in line.split(",")]
                if int(vals[0]) == m:
                    vals[1 + ibase] = f"{float(vals[1 + ibase]) + sign * h:.17E}"
                    out[i] = ", ".join(vals)
        (casedir / "perturbed.dat").write_text("\n".join(out))
        W.append(run(["parameter.ini", "perturbed.dat"], f"trace_fd{sign}")[0, 2])
    np.testing.assert_allclose(-(W[0] - W[1]) / (2 * h), raw, rtol=1e-5)


@pytest.mark.run_stage
@pytest.mark.shortrun
def test_converged_iteration_count(runargs_prefix, binpath, rundir, dryrun):
    """A run that converges reports and labels its state with the number of applied steps."""
    if dryrun:
        pytest.skip("dry run")
    casedir = rundir / "shortrun" / "converged_iteration_count"
    shutil.rmtree(casedir, ignore_errors=True)
    casedir.mkdir(parents=True)
    param = (Path(__file__).parent / "examples/analytic_gs_elliptok/parameter.ini").read_text()
    param = re.sub(r"(?im)^\s*maxiter\s*=.*$", "MaxIter = 5000", param)
    param = re.sub(r"(?im)^\s*minimize_tol\s*=.*$", "minimize_tol = 1.0e-6", param)
    (casedir / "parameter.ini").write_text(param)
    env = dict(os.environ, GVEC_TRACE_DIR=str(casedir / "trace"))
    subprocess.run(
        runargs_prefix + [binpath / "gvec", "parameter.ini"],
        cwd=casedir,
        env=env,
        check=True,
        capture_output=True,
    )
    steps = int(np.loadtxt(casedir / "trace" / "iterations.txt", ndmin=2)[-1, 0])
    assert 0 < steps < 5000
    states = sorted(casedir.glob("*_State_*.dat"))
    assert int(states[-1].stem.split("_")[-1]) == steps
    assert f"iterations {steps}" in (casedir / "trace" / "result.txt").read_text()


@pytest.mark.run_stage
@pytest.mark.shortrun
def test_fold_between_quadrature_points(runargs_prefix, binpath, rundir, dryrun):
    """
    A circular tokamak R = 3 + c(rho) cos(theta), Z = c(rho) sin(theta) has J_p = c' c. A quadratic
    spline c with c' = -1 at the knot rho = 1/2 and c' = 30 at all other knots folds the map for
    |rho - 1/2| < 0.0054, which lies between the last Gauss point of one element and the first of the
    next. GVEC must reject this state.
    """
    if dryrun:
        pytest.skip("dry run")
    casedir = rundir / "shortrun" / "fold_between_quadrature_points"
    shutil.rmtree(casedir, ignore_errors=True)
    casedir.mkdir(parents=True)
    t = np.r_[0, 0, 0, np.arange(1, 6) / 6, 1, 1, 1]
    d = 0.01 * np.array([30, 30, 30, -1, 30, 30, 30])
    c = np.zeros(8)
    for i in range(7):
        c[i + 1] = c[i] + d[i] * (t[i + 3] - t[i + 1]) / 2
    param = "\n".join(
        [
            "ProjectName = FOLD",
            "whichInitEquilibrium = 0",
            "init_LA = F",
            "nfp = 1",
            "X1_b_cos(0;0) = 3.0",
            f"X1_b_cos(1;0) = {c[-1]:.16e}",
            f"X2_b_sin(1;0) = {c[-1]:.16e}",
            "X1_a_cos(0;0) = 3.0",
            "iota_type = polynomial",
            "iota_coefs = (/ 0.5 /)",
            "pres_type = polynomial",
            "pres_coefs = (/ 0.0 /)",
            "sgrid_nElems = 6",
            "sgrid_grid_type = 0",
            "X1X2_deg = 2",
            "LA_deg = 2",
            "X1_mn_max = (/ 1, 0 /)",
            "X2_mn_max = (/ 1, 0 /)",
            "LA_mn_max = (/ 1, 0 /)",
            "MaxIter = 0",
            "which_visu = 0",
            "",
        ]
    )
    (casedir / "parameter.ini").write_text(param)

    def run(*args):
        return subprocess.run(
            runargs_prefix + [binpath / "gvec", "parameter.ini", *args],
            cwd=casedir,
            capture_output=True,
            text=True,
        )

    assert run().returncode == 0
    lines = (casedir / "FOLD_State_0000_00000000.dat").read_text().split("\n")
    out, var = [], None
    for line in lines:
        if line.startswith("##"):
            var = line.split()[1].rstrip(":")
        elif var in ("X1", "X2") and line.strip():
            vals = [v.strip() for v in line.split(",")]
            if int(vals[0]) == 1:
                line = ", ".join(vals[:2] + [f"{x:.16e}" for x in c])
        out.append(line)
    (casedir / "folded.dat").write_text("\n".join(out))
    folded = run("folded.dat")
    assert folded.returncode != 0
    assert "BETWEEN THE QUADRATURE POINTS" in folded.stdout + folded.stderr


class BaseTestPost:
    """Base class for postprocessing/converter tests

    required fixtures/parameters:
    - name: identifier used in the directory path
    - args: list of arguments to pass to the executable
    """

    exec: str | list[str]  # name of the executable

    @pytest.fixture(autouse=True)
    def testcasedir(
        self, postdir: Path, rundir: Path, testgroup: str, testcase: str, name: str, util
    ):
        """
        Generate the post directory at `{convdir}/{name}/{testgroup}/{testcase}` based on `{rundir}/{testgroup}/{testcase}`
        where name can include the identifier for different arguments
        """
        if not postdir.exists():
            postdir.mkdir()
        if not (postdir / name).exists():
            (postdir / name).mkdir()
        if not (postdir / name / "data").exists():
            (postdir / name / "data").symlink_to(Path(__file__).parent / "data")
        if not (postdir / name / testgroup).exists():
            (postdir / name / testgroup).mkdir()
        # create the testcase directory
        sourcedir = Path(__file__).parent / "examples" / testcase
        sourcerundir = rundir / testgroup / testcase
        targetdir = postdir / name / testgroup / testcase
        if targetdir.exists():
            shutil.rmtree(targetdir)
        # copy input files from examples/testcase
        shutil.copytree(sourcedir, targetdir, symlinks=True)
        if testcase == "cinquefoil":
            (targetdir / "cinquefoil.nc").symlink_to(sourcerundir / "cinquefoil.nc")
        # link to statefiles from run_stage
        states = sorted(sourcerundir.glob("*State*.dat"))
        for statefile in states:
            (targetdir / statefile.name).symlink_to(os.path.relpath(statefile, targetdir))
        with util.chdir(targetdir):
            yield

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        dryrun,
        annotations,
        artifact_pages_path,
    ):
        if isinstance(self.exec, str):
            args = runargs_prefix + [binpath / self.exec] + args
        else:
            args = runargs_prefix + [binpath / self.exec[0]] + self.exec[1:] + args
        states = sorted(Path(".").glob("*State*.dat"))
        # dryrun
        if dryrun:
            with open("dryrun.txt", "w") as file:
                file.write(f"found statefiles {states}\n")
                file.write(f"DRYRUN: execute:\n {args} \n")
            return
        # insert the last statefile
        assert len(states) > 0, "no statefile for post/converter found"
        if "STATEFILE" in args:
            args[args.index("STATEFILE")] = states[-1]
        # run
        with open("stdout.txt", "w") as stdout:
            stdout.write(f"RUNNING: \n {args} \n")
        with (
            open("stdout.txt", "a") as stdout,
            open("stderr.txt", "w") as stderr,
        ):
            subprocess.run(args, text=True, stdout=stdout, stderr=stderr)
        # add link to artifact (CI)
        for filename in ["stdout", "stderr"]:
            if casename := os.environ.get("CASENAME"):
                pages_convdir = f"CIpost_{casename}"
            else:
                pages_convdir = "."
            annotations["gvec-output"].append(
                dict(
                    external_link=dict(
                        label=f"{name}/{testgroup}/{testcase}/{filename}",
                        url=f"{artifact_pages_path}/{pages_convdir}/{name}/{testgroup}/{testcase}/{filename}.txt",
                    )
                )
            )


@pytest.mark.post_stage
class TestPost(BaseTestPost):
    exec = "gvec_post"

    @pytest.fixture(autouse=True)
    def adapt_parameters(self, util, testcasedir):
        # uncomment visualization flags
        util.adapt_parameter_file(
            "parameter.ini",
            "parameter.ini",
            visu1D="!-1",
            visu2D="!-1",
            visu3D="!-1",
            SFLout="!-1",
        )

    @pytest.fixture
    def name(self):
        return "post"

    @pytest.fixture
    def args(self):
        return ["parameter.ini", "STATEFILE"]

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        dryrun,
        annotations,
        artifact_pages_path,
        logger,
        require_pygvec,
    ):
        super().test_post(
            testgroup,
            testcase,
            binpath,
            runargs_prefix,
            name,
            args,
            dryrun,
            annotations,
            artifact_pages_path,
        )
        if dryrun:
            return

        helpers.assert_empty_stderr(slurm="srun" in runargs_prefix)
        helpers.assert_stdout_finished(message="GVEC POST FINISHED !")
        helpers.assert_stdout_no_NaN()
        helpers.assert_stdout_OpenMP_MPI()
        if require_pygvec:
            try:
                import gvec
            except ImportError:
                pytest.fail("Import Error: gvec")
            self.assert_boozer_consistency(logger)
        else:
            logger.info("pygvec not required, skipping boozer consistency check in test_post")
            return

    def assert_boozer_consistency(self, logger):
        """Check that the boozer-netCDF file (SFLout=2 in gvec_post) is consistent with the pygvec.EvaluationsBoozer."""

        boozerfiles = sorted(Path(".").glob("POST*boozer*.nc"))
        logger.info(f"Found {len(boozerfiles)} boozer-netCDF files")
        if len(boozerfiles) == 0:
            return

        boozer_post = xr.load_dataset(boozerfiles[-1])
        boozer_post["xyz"] = ("xyz", ["x", "y", "z"])  # reset xyz to utf-8

        parameterfile = Path("parameter.ini")
        statefile = sorted(Path(".").glob("*State*.dat"))[-1]
        parameters = gvec.util.read_parameters(parameterfile)
        Ms, Ns = list(
            zip(*[parameters.get(f"{var}_mn_max", (0, 0)) for var in ["X1", "X2", "LA"]])
        )
        if "SFLout_mn_max" in parameters:
            M, N = parameters["SFLout_mn_max"]
        else:
            M, N = 4 * max(Ms), 4 * max(Ns)

        assert set(boozer_post.data_vars) <= set(gvec.core.compute.QUANTITIES.keys()) | {
            "theta",
            "zeta",
            "NU_B",
        }
        state = gvec.State(parameterfile, statefile)
        boozer_py = state.evaluate_sfl(
            *boozer_post.data_vars,
            sfl="boozer",
            rho=boozer_post.rho,
            theta=boozer_post.theta_B,
            zeta=boozer_post.zeta_B,
            M=M,
            N=N,
        )

        errs = []
        vars = list(boozer_post.data_vars)
        for var in vars:
            diff = np.max(np.abs(boozer_post[var] - boozer_py[var]))
            norm = np.sqrt(np.max(boozer_post[var] ** 2 + boozer_py[var] ** 2) / 2)
            err = np.max(diff / norm).item()
            errs.append(err)
        errors = ", ".join(f"{var}: {err:.2e}" for var, err in zip(vars, errs) if err > 1e-12)
        assert np.max(errs) <= 1e-12, f"pointwise difference between post & pygvec: {errors}"


@pytest.mark.converter_stage
@pytest.mark.parametrize(
    "name, exec, msg, args",
    [
        (
            "to_gene",
            "test_gvec_to_gene",
            "TEST GVEC TO GENE",
            ["STATEFILE"],
        ),
        (
            "to_hopr",
            "test_gvec_to_hopr",
            "TEST GVEC TO HOPR",
            ["STATEFILE"],
        ),
    ]
    + [
        (
            f"to_castor3d-{i}",
            "convert_gvec_to_castor3d",
            "CONVERT GVEC TO CASTOR3D",
            args + ["STATEFILE", "gvec2castor3d_sfl.dat"],
        )
        for i, args in enumerate(
            [
                [
                    "--rpoints=7",
                    "--polpoints=12",
                    "--torpoints=8",
                    "--sflcoord=0",
                ],
                [
                    "--rpoints=8",
                    "--polpoints=11",
                    "--torpoints=9",
                    "--sflcoord=1",
                    "--factorsfl=2",
                ],
                [
                    "--rpoints=9",
                    "--polpoints=10",
                    "--torpoints=10",
                    "--sflcoord=2",
                    "--factorsfl=2",
                ],
                [
                    "--rpoints=6",
                    "--polpoints=10",
                    "--torpoints=10",
                    "--sflcoord=2",
                    "--factorsfl=2",
                    "--booz_relambda=0",
                ],
            ]
        )
    ]
    + [
        (
            "to_jorek",
            "convert_gvec_to_jorek",
            "CONVERT GVEC TO JOREK",
            [
                "--rpoints=8",
                "--npfactor=1",
                "--polpoints=12",
                "STATEFILE",
                "gvec2jorek_out.dat",
            ],
        )
    ],
    ids=[
        "to_gene",
        "to_hopr",
        "to_castor3d-0",
        "to_castor3d-1",
        "to_castor3d-2",
        "to_castor3d-3",
        "to_jorek",
    ],
)
class TestConverters(BaseTestPost):
    @pytest.fixture(autouse=True)
    def mark_xfail(self, request):
        if "frenet" in request.node.name:
            request.node.add_marker(
                pytest.mark.xfail(reason="hmap_frenet not implemented yet in converters")
            )
        if any([key in request.node.name for key in ["axisNB", "cinquefoil"]]):
            request.node.add_marker(
                pytest.mark.xfail(reason="hmap_axisNB not implemented yet in converters")
            )
        if "knot" in request.node.name:
            request.node.add_marker(
                pytest.mark.xfail(reason="hmap_knot not implemented yet in converters")
            )

    @pytest.fixture(autouse=True)
    def set_exec(self, exec):
        self.exec = exec

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        msg,
        dryrun,
        annotations,
        artifact_pages_path,
    ):
        super().test_post(
            testgroup,
            testcase,
            binpath,
            runargs_prefix,
            name,
            args,
            dryrun,
            annotations,
            artifact_pages_path,
        )
        if dryrun:
            return

        helpers.assert_empty_stderr("stderr.txt", slurm="srun" in runargs_prefix)
        helpers.assert_stdout_finished("stdout.txt", message=f"{msg} FINISHED!")


@pytest.mark.pygvec
@pytest.mark.converter_stage
@pytest.mark.parametrize("reparam", [False, True], ids=["default", "reparam"])
class TestToCAS3D(BaseTestPost):
    exec = ["pygvec", "to-cas3d"]

    @pytest.fixture
    def name(self):
        return "to_cas3d"

    @pytest.fixture
    def args(self, reparam):
        return [
            "--ns", "3",
            "--MN_out", "4", "4",
            "--MNfactor", "2",
            "--stellsym",
            "--pointwise",
            ] + (["--reparam"] if reparam else []) + [
            "--outputfile",
            "TestCAS3D",
        ]  # fmt: skip

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        dryrun,
        annotations,
        artifact_pages_path,
    ):
        super().test_post(
            testgroup,
            testcase,
            binpath,
            runargs_prefix,
            name,
            args,
            dryrun,
            annotations,
            artifact_pages_path,
        )
        if dryrun:
            return

        with open("stderr.txt") as file:
            lines = file.readlines()
            assert "done" in lines[-2]

        assert Path("TestCAS3D.nc").exists()
        boozft = xr.load_dataset("TestCAS3D.nc")
        for var in boozft.variables:
            assert "long_name" in boozft[var].attrs
            assert "symbol" in boozft[var].attrs

        assert Path("TestCAS3D_pw.nc").exists()
        booz = xr.load_dataset("TestCAS3D_pw.nc")
        for var in booz.variables:
            assert "long_name" in booz[var].attrs
            assert "symbol" in booz[var].attrs


@pytest.mark.pygvec
@pytest.mark.converter_stage
class TestToGIST(BaseTestPost):
    exec = ["pygvec", "to-gist"]

    @pytest.fixture
    def name(self):
        return "to_gist"

    @pytest.fixture
    def args(self):
        return [
            "--rho", "0.5",
            "--MNfactor", "2",
            "--flip", "tor",
            "--projectname", "TestGIST",
        ]  # fmt: skip

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        dryrun,
        annotations,
        artifact_pages_path,
    ):
        super().test_post(
            testgroup,
            testcase,
            binpath,
            runargs_prefix,
            name,
            args,
            dryrun,
            annotations,
            artifact_pages_path,
        )
        if dryrun:
            return

        with open("stderr.txt") as file:
            lines = file.readlines()
            assert len(lines) == 0, f"non-empty stderr:\n{''.join(lines)}"

        assert Path("TestGIST_s025.gist.txt").exists()
        with open("TestGIST_s025.gist.txt") as file:
            nml = f90nml.read(file)
            assert {"parameters"} == set(nml.keys())
            assert {"s0", "my_dpdx", "q0", "shat", "gridpoints", "n_pol"} <= set(
                nml["parameters"].keys()
            )
        with open("TestGIST_s025.gist.txt") as file:
            for line in file:
                if line.strip() == "/":
                    break
            data = np.loadtxt(file)
            assert data.shape == (nml["parameters"]["gridpoints"], 8)


@pytest.mark.pygvec
@pytest.mark.converter_stage
class TestInfo(BaseTestPost):
    exec = ["pygvec", "info"]

    @pytest.fixture
    def name(self):
        return "info"

    @pytest.fixture
    def args(self):
        return ["--raw"]

    def test_post(
        self,
        testgroup,
        testcase,
        binpath,
        runargs_prefix,
        name,
        args,
        dryrun,
        annotations,
        artifact_pages_path,
    ):
        super().test_post(
            testgroup,
            testcase,
            binpath,
            runargs_prefix,
            name,
            args,
            dryrun,
            annotations,
            artifact_pages_path,
        )
        if dryrun:
            return

        with open("stderr.txt") as file:
            lines = file.readlines()
            assert len(lines) == 0, f"non-empty stderr:\n{''.join(lines)}"

        with open("stdout.txt") as file:
            lines = file.readlines()
            assert len(lines) > 0, "empty stdout"
            assert "frame_linking_number" in "\n".join(lines)


@pytest.mark.regression_stage
def test_regression(
    testgroup,
    testcase,
    rundir,
    refdir,
    dryrun,
    logger,
    reg_rtol,
    reg_atol,
    extra_ignore_patterns,
):
    """
    Regression test of example GVEC runs and restarts.

    Compares all statefiles in `{rundir}/{testgroup}/{testcase}` with the corresponding statefiles in
    `{refdir}/{testgroup}/{testcase}` using `helpers.assert_equal_files`.
    """
    # the two directories to compare
    testcaserundir = rundir / testgroup / testcase
    testcaserefdir = refdir / testgroup / testcase
    # skip if any of the two directories do not exist
    if not testcaserundir.exists():
        logger.error("Testcase does not exist")
        pytest.fail("Testcase does not exist")
    if not testcaserefdir.exists():
        logger.error("Reference does not exist")
        pytest.fail("Reference does not exist")
    # compare the list of files in the two directories
    runfiles, reffiles = (
        set(
            [
                file
                for file in os.listdir(directory)
                if "dryrun" not in file and not file.endswith("~")
            ]
        )
        for directory in [testcaserundir, testcaserefdir]
    )
    # dry-run
    if dryrun:
        with open(testcaserundir / "dryrun-regression", "w") as file:
            file.write(
                f"DRYRUN: compare directories:\n{testcaserundir}\nwith\n{testcaserefdir}\n"
            )
            file.write(f"DRYRUN: compare files: {runfiles}\n")
        return
    # compare output to reference
    results = {}
    num_statefiles = 0
    num_diff_files = 0
    num_diff_lines = 0
    num_warnings = 0
    for filename in runfiles & reffiles:
        # skip symbolic links (mostly unreachable input)
        if (testcaserundir / filename).is_symlink():
            results[filename] = "symlink"
            continue
        # statefiles
        elif re.match(r".*_State_[\d_]*\.dat", filename):
            num = helpers.check_diff_files(
                testcaserundir / filename,
                testcaserefdir / filename,
                ignore_regexs=[r".*/.*"] + extra_ignore_patterns,  # ignore lines with a path
                atol=reg_atol,
                rtol=reg_rtol,
            )
            num_statefiles += 1
        elif re.match(r"log.*\.csv", filename):
            num = helpers.check_diff_files(
                testcaserundir / filename,
                testcaserefdir / filename,
                ignore_regexs=extra_ignore_patterns,
                ignore_columns=[1],
                atol=reg_atol,
                rtol=reg_rtol,
            )
        elif filename == "stdout.txt":
            num = helpers.check_diff_files(
                testcaserundir / filename,
                testcaserefdir / filename,
                ignore_regexs=[
                    r".* |- .*",
                    r".*GIT_.*",
                    r".*CMAKE.*",
                    r".*sec.*",
                    r".*date.*",
                    r".*PosixPath.*",
                    r"^[\s=]*$",
                    r"100%\| \.\.\. of",
                    r".*==> entering.*",
                    r".*<==  exiting.*",
                ]
                + extra_ignore_patterns,
                warn_regexs=[
                    "Number of OpenMP threads",
                    "Number of MPI tasks",
                    "GIT_",
                    "CMAKE",
                ],
                atol=reg_atol,
                rtol=reg_rtol,
            )
        else:
            results[filename] = "ignored"
            continue
        num_warnings += num[2]
        if num[0] > 0 or num[1] > 0:
            num_diff_files += 1
            num_diff_lines += num[0] + num[1]
            if num[0] and num[1]:
                results[filename] = "t&ndiff"
            elif num[0]:
                results[filename] = "txtdiff"
            else:
                results[filename] = "numdiff"
        else:
            results[filename] = "success"
    if num_statefiles == 0:
        logger.warning("Did not compare any statefiles!?")
        pytest.raised_warnings = True
    if num_warnings > 0:
        logger.warning(f"Found {num_warnings} warnings!")
        pytest.raised_warnings = True
    logger.info(f"{' SUMMARY ':=^80}")
    red, green, reset = "\x1b[31;20m", "\x1b[32;20m", "\x1b[0m"
    for filename, result in sorted(results.items(), key=lambda x: (x[1], x[0])):
        if result == "success":
            logger.info(f"... {green}{result}{reset} : {filename}")
        elif result in ["ignored", "symlink"]:
            logger.debug(f"... {result} : {filename}")
        else:
            logger.error(f"... {red}{result}{reset} : {filename}")
    for filename in runfiles - reffiles:
        logger.error(f"... {red}extra{reset}   : {filename}")
    for filename in reffiles - runfiles:
        logger.error(f"... {red}missing{reset} : {filename}")
    if num_diff_files > 0 or runfiles != reffiles:
        msg = (
            f"Found {num_diff_files} different files with {num_diff_lines} different lines, "
            f"{len(runfiles - reffiles)} additional files and {len(reffiles - runfiles)} missing files."
        )
        logger.info(f"{' SUMMARY ':=^80}")
        logger.error(msg)
        raise AssertionError(msg)
