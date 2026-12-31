####################################################################################################
#                                          test_graph.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-10-07                                                                              #
#                                                                                                  #
# Purpose: The GUI's graph without the GUI: its blocks, its wires, what it runs and keeps, and     #
#          that the script it writes, run outside it, makes exactly what it made.                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import builtins
import json
import threading

import numpy as np
import pytest

from mrsuite import externals
from mrsuite.datasets import challenge2016
from mrsuite.gui import blocks, catalog
from mrsuite.gui.graph import Graph, applied, brief, export, exports, thumb, traces
from tests.conftest import needs_fsl_mrs, needs_mrsvalidate, needs_octave

needs_challenge = pytest.mark.skipif(not challenge2016.BASIS.exists(),
                                     reason="challenge submodule not checked out")


#***********#
#   graph   #
#***********#
@pytest.fixture
def graph():
    """Two challenge spectra, broadened, then fitted with their water reference, and their
    SNR on a branch of its own."""
    pytest.importorskip("fsl_mrs")                     # the fit's form is FSL-MRS's
    graph = Graph()
    data = graph.add("ismrm2016")
    graph.set(data, "n", 2)
    broaden = graph.add("apodization")
    graph.set(broaden, "amount", [5.0])
    fit = graph.add("lcm-fit")
    graph.set(fit, "basis", str(challenge2016.BASIS))
    graph.set(fit, catalog.MORE, {"te": 0.030, "tr": 2.0})
    snr = graph.add("snr")
    graph.connect(data, "spectra", broaden, "data")
    graph.connect(broaden, "out", fit, "data")
    graph.show(fit, "water")
    graph.connect(data, "water", fit, "water")
    graph.connect(data, "spectra", snr, "data")
    return graph


#************#
#   blocks   #
#************#
@pytest.mark.parametrize("bridge", ["fsl_mrs", "fid_a", "osprey", "spant", "mrspeclab"])
def test_every_block_names_a_function_its_toolbox_has(bridge):
    try:
        have = set(catalog.functions(bridge, everything=True))
    except Exception as err:                           # noqa: BLE001 - a toolbox not here
        pytest.skip(f"{bridge} not available: {err}")
    named = {f for b in blocks.BLOCKS.values() for where, f in b.options if where == bridge}

    assert named and named <= have, named - have


#*******************************************************#
#   every block but a fit offers steps of its toolbox   #
#*******************************************************#
@pytest.mark.parametrize("bridge", ["fsl_mrs", "fid_a", "osprey", "spant", "mrspeclab"])
def test_every_block_but_a_fit_offers_steps_of_its_toolbox(bridge):
    """Takes spectra first, as a step does (a fit's own wrapping takes them too)."""
    try:
        steps = set(catalog.module(bridge).steps())
    except Exception as err:                           # noqa: BLE001 - a toolbox not here
        pytest.skip(f"{bridge} not available: {err}")
    named = {f for b in blocks.BLOCKS.values() if b.group != "fit"
             for where, f in b.options if where == bridge}

    assert named and named <= steps, named - steps


#*************************************#
#   a plain function block is found   #
#*************************************#
def test_a_plain_function_block_is_found():
    signature, _ = catalog.about("mrsuite.datasets.challenge2016", "snr")

    assert list(signature.parameters) == ["data"]


#************#
#   script   #
#************#
@needs_challenge
def test_the_script_makes_what_the_graph_made(graph):
    graph.run()
    namespace = {}
    exec(graph.script(), namespace)

    made, again = graph.output("n3"), namespace["fsl_mrs_fit"]
    assert [r.conc("molarity") for r in again] == [r.conc("molarity") for r in made]
    assert np.array_equal(namespace["snr"], graph.output("n4"))
    assert "ismrm2016_spectra, ismrm2016_water, ismrm2016_truth = challenge2016.load(n=2)" \
        in graph.script()


#***************************************************#
#   a script up to a block has only what it needs   #
#***************************************************#
@needs_challenge
def test_a_script_up_to_a_block_has_only_what_it_needs(graph):
    script = graph.script("n4")

    assert "snr = challenge2016.snr(ismrm2016_spectra)" in script
    assert "fsl_mrs" not in script


#************#
#   reruns   #
#************#
@needs_challenge
def test_a_change_reruns_only_the_blocks_from_it(graph):
    graph.run()
    data, broadened, snr = (graph.nodes[k].made for k in ("n1", "n2", "n4"))
    graph.set("n3", catalog.MORE, {"te": 0.030, "tr": 3.0})

    assert graph.nodes["n3"].made is None, "what the changed block made is dropped"
    graph.run()
    assert (graph.nodes["n1"].made, graph.nodes["n2"].made, graph.nodes["n4"].made) == \
        (data, broadened, snr), "the blocks before it and beside it did not run again"
    assert graph.nodes["n3"].made is not None


#***************************************************#
#   running up to a block runs only what it needs   #
#***************************************************#
@needs_challenge
def test_running_up_to_a_block_runs_only_what_it_needs(graph):
    graph.run("n4")

    assert [k for k, n in graph.nodes.items() if n.made is not None] == ["n1", "n4"]


#************************************************************#
#   an edit while running drops what the run made after it   #
#************************************************************#
@needs_challenge
def test_an_edit_while_running_drops_what_the_run_made_after_it(graph):
    graph.run(progress=lambda k: k == "n3" and graph.set("n2", "amount", [3.0]))

    assert graph.nodes["n2"].made is None and graph.nodes["n3"].made is None
    graph.run()
    assert graph.nodes["n3"].made is not None


#********************************************************#
#   what a block makes while another is edited is kept   #
#********************************************************#
@needs_challenge
@pytest.mark.parametrize("edited, kept", [("n4", True), ("n2", False)])
def test_what_a_block_makes_while_another_is_edited_is_kept(graph, monkeypatch, edited, kept):
    """An edit from the page, in its own thread, while the broadening runs: of a block
    beside it (the SNR) the broadening's result stays; of the broadening itself, it goes."""
    def edit():
        page = threading.Thread(target=graph.set, args=(edited, catalog.MORE, {"x": 1}))
        page.start()
        page.join()

    code = graph.code
    monkeypatch.setattr(builtins, "page_edits", edit, raising=False)
    monkeypatch.setattr(graph, "code", lambda k: (lambda line, imports, names: (
        line + "\npage_edits()" if k == "n2" else line, imports, names))(*code(k)))

    assert graph.run() is False, "an edit stops the run"
    assert (graph.nodes["n2"].made is not None) == kept
    assert graph.nodes["n1"].made is not None


#*************************************************************#
#   files loaded changed drop what the blocks after it made   #
#*************************************************************#
def test_files_loaded_changed_drop_what_the_blocks_after_it_made(tmp_path):
    graph = Graph()
    read, snr = graph.add("load"), graph.add("snr")
    graph.set(read, "entries", [(str(tmp_path / "a.nii.gz"), "data", "a", "nifti")])
    graph.connect(read, "data", snr, "data")
    graph.nodes[snr].made = {"snr": 1.0}

    graph.set(read, "entries", [(str(tmp_path / "a.dat"), "data", "a", "twix")])

    assert graph.nodes[snr].made is None and graph.edges, "the name is still there"
    graph.set(read, "entries", [(str(tmp_path / "a.dat"), "metab", "a", "twix")])
    assert not graph.edges, "a name gone takes its wires"


#***********#
#   basis   #
#***********#
@needs_challenge
@pytest.mark.skipif(not (externals.path("basic") / "basis_converter").exists(),
                    reason="BasiC not fetched")
def test_a_basis_set_block_gives_a_fit_its_basis(tmp_path, monkeypatch):
    """The challenge's own basis, read by BasiC and written again, fits as the original,
    and the fit says which basis it was."""
    monkeypatch.setenv("MRSUITE_HOME", str(tmp_path))
    graph = Graph()
    data, basis, fit, given = (graph.add(k) for k in ("ismrm2016", "basis", "lcm-fit",
                                                         "lcm-fit"))
    graph.set(data, "n", 1)
    graph.set(basis, "files", [str(challenge2016.BASIS)])
    graph.set(given, "basis", str(challenge2016.BASIS))
    for target in (fit, given):
        graph.connect(data, "spectra", target, "data")
    graph.connect(basis, "basis", fit, "basis")

    assert graph.run()
    namespace = {}
    exec(graph.script(), namespace)

    assert f"basis = io.basis([{str(challenge2016.BASIS)!r}])\n" in graph.script()
    made = graph.output(basis)
    assert made.names == namespace["basis"].names and len(made.names) == 21
    assert made.checksum() == namespace["basis"].checksum()
    conc = [r.conc("raw") for r in graph.output(fit)]
    assert conc == [pytest.approx(r.conc("raw"), rel=1e-3)          # basis to print precision
                    for r in graph.output(given)]
    assert conc == [r.conc("raw") for r in namespace["fsl_mrs_fit"]]
    said = json.loads(graph.output(fit)[0].provenance[-1]["Details"])
    assert said["kwargs"]["basis"]["basis"]["sha256"] == made.checksum()


#**********#
#   load   #
#**********#
def test_a_load_block_has_an_output_per_name_before_it_runs(study):
    """Its names, known ones first, truth as truth; what it loads, written out in full."""
    graph = Graph()
    load, fit = graph.add("load"), graph.add("lcm-fit")
    (study / "truth.json").write_text('{"NAA": 1.0}')
    chosen = [(str(study / "truth.json"), "truth", "one", "truth"),
              (str(study / "extra/press_metab_PFL.nii.gz"), "metab", "one", "nifti"),
              (str(study / "sub-02/mrs/sub-02_acq-press_mrsref.nii.gz"), "water", "one", "nifti")]
    graph.set(load, "entries", chosen)

    assert [(p.name, p.kind) for p in graph.ports(load)[1]] == [
        ("water", "spectra"), ("truth", "truth"), ("metab", "spectra")]
    graph.connect(load, "metab", fit, "data")
    graph.ask(fit)
    graph.show(fit, "water")                        # a port once put on the block
    graph.connect(load, "water", fit, "water")
    assert graph.run(load)
    assert graph.output(load, "truth") == [{"NAA": 1.0}]
    assert len(graph.output(load, "metab").list()) == 1
    assert all(repr(c) in graph.script() for c in chosen)
    assert f"{graph.nodes[load].name}['water']" in graph.script()
    assert Graph.from_dict(graph.to_dict()).nodes[load].values["entries"] == chosen


#*************************************************************************#
#   a load given the same files again keeps what it found and its wires   #
#*************************************************************************#
def test_a_load_given_the_same_files_again_keeps_what_it_found_and_its_wires(study):
    """A GE P-file's own water reference, found when it ran, stays wired."""
    graph = Graph()
    load, step = graph.add("load"), graph.add("averaging")
    entries = [(str(study / "extra/press_metab_PFL.nii.gz"), "data", "x", "nifti")]
    graph.set(load, "entries", entries)
    graph.nodes[load].found = ["data", "water"]
    graph.connect(load, "water", step, "data")

    graph.set(load, "entries", list(entries))

    assert graph.edges and graph.nodes[load].found == ["data", "water"]


#**********************************#
#   a load without files says so   #
#**********************************#
def test_a_load_without_files_says_so():
    graph = Graph()
    load = graph.add("load")

    with pytest.raises(ValueError, match="add files or folders"):
        graph.code(load)


#***************#
#   basis add   #
#***************#
@needs_challenge
@pytest.mark.skipif(not (externals.path("basic") / "basis_converter").exists(),
                    reason="BasiC not fetched")
def test_spectra_and_basis_sets_wired_into_a_basis_set_become_its_functions():
    """Each by its name there; a name in two refused until one is kept, and the script
    says which."""
    graph = Graph()
    data, basis, other, add = (graph.add(k) for k in ("ismrm2016", "basis", "basis",
                                                       "basis-add"))
    graph.set(data, "n", 1)
    for b in (basis, other):
        graph.set(b, "files", [str(challenge2016.BASIS)])
    graph.connect(basis, "basis", add, "basis")
    graph.connect(data, "water", add, "more")

    assert graph.run()
    assert graph.output(add).names[-1] == "water" and len(graph.output(add).names) == 22
    assert "io.merge_basis(basis, {'water': ismrm2016_water})" in graph.script()
    graph.connect(other, "basis", add, "more")
    with pytest.raises(ValueError, match="a name in two places"):
        graph.run()
    keep = {n: "basis" for n in graph.output(basis).names if n != "Cr"} | {"Cr": "basis_2"}
    graph.set(add, "keep", keep)
    assert graph.run() and graph.output(add).names == list(keep)            # no water
    assert f"keep={keep!r}" in graph.script()
    fit = graph.add("lcm-fit")
    graph.connect(add, "basis", fit, "basis")                   # a basis port takes it


#**********************************************************#
#   wires into one input are named by block or by output   #
#**********************************************************#
def test_wires_into_one_input_are_named_by_block_or_by_output():
    """A load's outputs by their names; two of the same name by their block's too."""
    graph = Graph()
    load, again, merge = graph.add("load"), graph.add("load"), graph.add("basis-add")
    graph.set(load, "entries", [("a.nii.gz", "mm", "g", "nifti"),
                                ("b.nii.gz", "water", "g", "nifti")])
    graph.set(again, "entries", [("c.nii.gz", "mm", "g", "nifti")])
    for source in (load, again):
        graph.connect(source, "mm", merge, "more")
    graph.connect(load, "water", merge, "more")

    assert [label for label, _ in graph.labels(merge, "more")] == ["mm", "load_2_mm", "water"]
    assert graph._wires(graph.nodes[merge])["more"] == \
        "{'mm': load['mm'], 'load_2_mm': load_2['mm'], 'water': load['water']}"


#***********#
#   files   #
#***********#
def test_spectra_cannot_be_wired_into_the_files_a_block_reads():
    graph = Graph()
    data, basis = graph.add("ismrm2016"), graph.add("basis")

    with pytest.raises(ValueError, match="cannot go into"):
        graph.connect(data, "spectra", basis, "files")


#*************#
#   convert   #
#*************#
@needs_challenge
@pytest.mark.skipif(not (externals.path("basic") / "basis_converter").exists(),
                    reason="BasiC not fetched")
def test_a_converted_basis_set_is_the_one_wired_in(tmp_path, monkeypatch):
    monkeypatch.setenv("MRSUITE_HOME", str(tmp_path))
    graph = Graph()
    basis, convert = graph.add("basis"), graph.add("basis-convert")
    graph.set(basis, "files", [str(challenge2016.BASIS)])
    graph.set(convert, "folder", str(tmp_path / "run"))
    graph.set(convert, "tool", "jmrui")
    graph.connect(basis, "basis", convert, "basis")

    assert graph.run()
    written = graph.output(convert)
    exec(graph.script().replace(str(tmp_path / "run"), str(tmp_path / "script")), {})

    assert sorted(p.stem for p in written) == sorted(graph.output(basis).names)
    assert [p.read_text().replace("/run/", "/script/") for p in written] == \
        [(tmp_path / "script" / p.name).read_text() for p in written]   # each names itself


#***********#
#   kinds   #
#***********#
@needs_fsl_mrs
def test_a_basis_set_and_converted_files_go_only_where_they_fit():
    """A basis is no spectra, and files written for another tool are no basis either."""
    graph = Graph()
    basis, convert, broaden, fit, other = (graph.add(k) for k in (
        "basis", "basis-convert", "apodization", "lcm-fit", "basis"))
    for source, output in ((basis, "basis"), (convert, "files")):
        with pytest.raises(ValueError, match="cannot go into spectra"):
            graph.connect(source, output, broaden, "data")
    with pytest.raises(ValueError, match="files cannot go into basis"):
        graph.connect(convert, "files", fit, "basis")
    with pytest.raises(ValueError, match="spectra cannot go into basis"):
        graph.connect(graph.add("ismrm2016"), "spectra", convert, "basis")
    graph.connect(basis, "basis", fit, "basis")
    graph.connect(basis, "basis", convert, "basis")
    graph.connect(convert, "files", other, "files")

    assert [e.input for e in graph.edges] == ["basis", "basis", "files"]


#***********#
#   thumb   #
#***********#
def test_a_file_made_shows_its_name():
    from pathlib import Path

    assert thumb(Path("/x/basis.BASIS")) == {"kind": "text", "text": "basis.BASIS"}


#***************#
#   basis set   #
#***************#
def test_a_basis_set_is_drawn_by_metabolite_and_written_out_as_a_basis_file(tmp_path,
                                                                           monkeypatch):
    """Two peaks, at 2.01 and 3.03 ppm on a set centred at 3.0, as Osprey's are."""
    from mrsuite.core.basis import Basis

    monkeypatch.setenv("MRSUITE_HOME", str(tmp_path))
    t = np.arange(2048) / 4000.0
    fids = np.array([np.exp(2j * np.pi * (ppm - 3.0) * 123.2 * t - t * 20)
                     for ppm in (2.01, 3.03)])
    basis = Basis(["NAA", "Cr"], fids, 4000.0, 123.2, centre=3.0)
    if not (externals.path("basic") / "basis_converter").exists():
        pytest.skip("BasiC not fetched")

    ppm, ys, labels = traces(basis)
    line = thumb(basis)
    written, = export(basis, tmp_path / "out", "set", "basis")

    assert labels == ["NAA", "Cr"]
    assert np.allclose([ppm[np.argmax(y)] for y in ys], [2.01, 3.03],   # the nearest point
                       atol=(ppm[1] - ppm[0]) / 2)
    assert line["kind"] == "spectra" and len(line["faint"]) == 2, "a line per basis spectrum"
    assert all(0 <= v <= 1 for y in line["faint"] for v in y) and line["line"] is None
    assert np.mean(line["faint"][1]) > np.mean(line["faint"][0]), "stacked: Cr drawn above NAA"
    assert line["label"] == "2 basis functions"
    assert exports(basis) == ["basis"] and written == tmp_path / "out" / "set.BASIS"
    assert written.read_bytes() == basis.lcmodel().read_bytes()


#************#
#   errors   #
#************#
@needs_challenge
def test_a_failure_is_kept_on_its_block(graph):
    graph.set("n3", catalog.MORE, None)                # no echo time for water scaling

    with pytest.raises(ValueError, match="echo and repetition time"):
        graph.run()
    assert "echo and repetition time" in graph.nodes["n3"].error
    graph.set("n3", catalog.MORE, {"te": 0.030, "tr": 2.0})
    assert graph.nodes["n3"].error is None


#*****************************************#
#   a value of another type is a change   #
#*****************************************#
def test_a_value_of_another_type_is_a_change():
    """1 then True, or 5 then 5.0, compared equal: the box showed the new value while the
    run and the script kept the old one."""
    graph = Graph()
    k = graph.add("ismrm2016")
    graph.set(k, "n", 1)
    graph.set(k, "n", True)

    assert graph.nodes[k].values["n"] is True


#*********************************************#
#   a failure stops only what depends on it   #
#*********************************************#
@needs_challenge
def test_a_failure_stops_only_what_depends_on_it():
    """One branch failing left the others unrun too: four fitters on one dataset, the first
    one not installed, and none of the rest ran."""
    graph = Graph()
    source = graph.add("ismrm2016")
    graph.set(source, "n", 1)
    broken = graph.add("averaging")                       # nothing wired into its data
    after = graph.add("averaging")
    graph.connect(broken, "out", after, "data")
    fine = graph.add("conjugate")
    graph.choose(fine, 2)                                 # nifti_mrs's, which every install has
    graph.connect(source, "spectra", fine, "data")

    with pytest.raises(ValueError, match="wire something into data"):
        graph.run()

    assert graph.nodes[broken].error and graph.nodes[after].made is None
    assert graph.nodes[fine].made is not None, "the branch that does not depend on it ran"


#***********************************#
#   an input left unwired is said   #
#***********************************#
def test_an_input_left_unwired_is_said():
    graph = Graph()
    graph.add("averaging")

    with pytest.raises(ValueError, match="wire something into data"):
        graph.run()


#**************#
#   in order   #
#**************#
def test_arguments_octave_takes_in_order_are_set_in_order():
    """One left out before one set is its default where FID-A writes it plainly (nsd=3);
    where FID-A works it out (M), it has to be set."""
    graph = Graph()
    data = graph.add("ismrm2016")
    plain, worked = graph.add("fid_a:op_rmbadaverages"), graph.add("fid_a:op_removeWater")
    for step in (plain, worked):
        graph.connect(data, "spectra", step, "data")
    graph.set(plain, "domain", "f")
    graph.set(worked, "plot_bool", 0)

    assert "fid_a.step.op_rmbadaverages(3, 'f')" in graph.code(plain)[0]
    with pytest.raises(ValueError, match="set M too"):
        graph.code(worked)
    graph.set(worked, "M", 100)
    assert "fid_a.step.op_removeWater([4.4, 5], 30, 100, 0)" in graph.code(worked)[0]


#***********#
#   wires   #
#***********#
def test_wires_keep_to_their_kinds_and_make_no_loops():
    graph = Graph()
    data, fit, again = graph.add("ismrm2016"), graph.add("lcm-fit"), graph.add("averaging")

    with pytest.raises(ValueError, match="truth cannot go into spectra"):
        graph.connect(data, "truth", fit, "data")
    graph.connect(data, "spectra", again, "data")
    graph.connect(data, "water", again, "data")
    assert [e.output for e in graph.edges] == ["water"], "an input takes one wire"
    with pytest.raises(ValueError, match="loop"):
        graph.connect(again, "out", again, "data")


#************************************************************************#
#   a block the user names keeps its name in the script and the scores   #
#************************************************************************#
@needs_mrsvalidate
def test_a_block_the_user_names_keeps_its_name_in_the_script_and_the_scores(tmp_path):
    """The name is the block's variable in the script and its method in a score's table;
    another toolbox keeps it, a saved graph too, and a name Python or the script cannot
    take, or another block's, is refused."""
    graph = Graph()
    data, one, two, score = (graph.add(k) for k in
                             ("ismrm2016", "lcm-fit", "lcm-fit", "errors"))
    for fit in (one, two):
        graph.connect(data, "spectra", fit, "data")
        graph.connect(fit, "out", score, "methods")
    graph.connect(data, "truth", score, "truth")
    graph.set(score, "references", "optimal")

    graph.rename(two, "wand_then_lcmodel")
    graph.choose(two, 1)

    assert graph.nodes[two].name == "wand_then_lcmodel"
    assert "wand_then_lcmodel = " in graph.script()
    assert "'wand_then_lcmodel': wand_then_lcmodel" in graph.code(score)[0]
    graph.save(tmp_path / "g.json")
    assert Graph.load(tmp_path / "g.json").nodes[two].name == "wand_then_lcmodel"
    for bad in ("WAND + LCModel", "class", "challenge2016", graph.nodes[one].name,
                f"{graph.nodes[data].name}_truth"):               # another's output
        with pytest.raises(ValueError):
            graph.rename(two, bad)
    graph.rename(one, "fit_spectra")
    with pytest.raises(ValueError):
        graph.rename(data, "fit")                                 # its output another's name


#********************************************#
#   an input taking many gets them by name   #
#********************************************#
@needs_mrsvalidate
def test_an_input_taking_many_gets_them_by_name():
    graph = Graph()
    data, one, two, score = (graph.add(k) for k in
                             ("ismrm2016", "lcm-fit", "lcm-fit", "errors"))
    for fit in (one, two):
        graph.connect(data, "spectra", fit, "data")
        graph.connect(fit, "out", score, "methods")
    graph.connect(data, "truth", score, "truth")
    graph.set(score, "references", "optimal")
    graph.set(score, "output_dir", "runs")

    assert graph.code(score)[0] == (
        "errors_ = mrsvalidate.score({'fsl_mrs_fit': fsl_mrs_fit, "
        "'fsl_mrs_fit_2': fsl_mrs_fit_2}, ismrm2016_truth, references=['optimal'], "
        "output_dir='runs', metrics={'mae': mrsvalidate.mae})")


#**************#
#   analyses   #
#**************#
@needs_mrsvalidate
def test_a_score_offers_its_analyses_and_their_own_arguments():
    """Another analysis keeps the reference and drops the last one's arguments; one that
    needs arguments of its own says so, and gets them by partial."""
    graph = Graph()
    score = graph.add("method-comparison")
    graph.connect(graph.add("lcm-fit"), "out", score, "methods")
    graph.connect(graph.add("ismrm2016"), "truth", score, "truth")
    graph.set(score, "references", "tCr")
    graph.set(score, "scale", "sd")
    b = blocks.BLOCKS["method-comparison"]

    assert [f.name for f in graph.fields(score)] == [
        "references", "output_dir", "x_axis", "location", "scale", "loa_method", "conditional",
        "ci_method", "confidence_level", "n_bootstrap", "n_ci_grid", "seed"]
    assert "partial(method_comparison.bland_altman, scale='sd')" in graph.code(score)[0]
    graph.choose(score, [f for _, f in b.analyses].index("deming"))
    assert graph.nodes[score].values == {"references": "tCr"}
    with pytest.raises(ValueError, match="set reference_error_variance, test_error_variance"):
        graph.code(score)
    graph.set(score, "reference_error_variance", 1.0)
    graph.set(score, "test_error_variance", 2.0)
    line, imports, _ = graph.code(score)
    assert "metrics={'deming': partial(method_comparison.deming, reference_error_variance=1.0, " \
        "test_error_variance=2.0)}" in line
    assert {"from functools import partial",
            "from mrsvalidate.analysis import method_comparison"} <= imports


#*************************************************************************#
#   a saved score keeps its analysis and a reference left unset is said   #
#*************************************************************************#
def test_a_saved_score_keeps_its_analysis_and_a_reference_left_unset_is_said(tmp_path):
    graph = Graph()
    score = graph.add("errors")
    graph.connect(graph.add("lcm-fit"), "out", score, "methods")
    graph.connect(graph.add("ismrm2016"), "truth", score, "truth")

    with pytest.raises(ValueError, match="set references"):
        graph.code(score)
    graph.choose(score, 2)                                          # rmse
    assert Graph.from_dict(graph.to_dict()).nodes[score].option == 2


#*********************************************************************#
#   wires into one input never share a name nor take another inputs   #
#*********************************************************************#
def test_wires_into_one_input_never_share_a_name_nor_take_another_inputs():
    graph = Graph()
    named, load, merge = graph.add("basis"), graph.add("load"), graph.add("basis-add")
    again = graph.add("load")
    graph.set(load, "entries", [("a.nii.gz", "load_2_x", "g", "nifti"),
                                ("b.nii.gz", "x", "g", "nifti")])
    graph.set(again, "entries", [("c.nii.gz", "x", "g", "nifti")])
    for source, output in ((named, "basis"), (load, "load_2_x"), (load, "x"), (again, "x")):
        graph.connect(source, output, merge, "more")

    labels = [label for label, _ in graph.labels(merge, "more")]

    assert labels == ["basis_basis", "load_2_x", "x", "load_2_x_2"]


#*******************************************#
#   every analysis score runs has a block   #
#*******************************************#
@needs_mrsvalidate
def test_every_analysis_score_runs_has_a_block():
    from mrsuite.bridges import mrsvalidate

    offered = [(where.rsplit(".", 1)[-1], f) for b in blocks.BLOCKS.values()
               for where, f in b.analyses]

    assert sorted(offered) == sorted([("mrsvalidate", "mae"), ("mrsvalidate", "bias"),
                                      *(tuple(k.split(".")) for k in mrsvalidate.analyses())])


#*************************************************************#
#   scores of fits draw on a radar as the script draws them   #
#*************************************************************#
@needs_challenge
@needs_mrsvalidate
def test_scores_of_fits_draw_on_a_radar_as_the_script_draws_them(graph):
    """MOSAE and Lin's CCC of one fit, on one radar; the script makes the same tables."""
    data, fit = "n1", "n3"
    mosae, ccc, radar = graph.add("mosae"), graph.add("agreement"), graph.add("radar")
    for score in (mosae, ccc):
        graph.connect(fit, "out", score, "methods")
        graph.connect(data, "truth", score, "truth")
        graph.connect(score, "scores", radar, "scores")
    graph.set(ccc, "references", "optimal")

    assert graph.run()
    namespace = {}
    exec(graph.script(), namespace)

    drawn = graph.output(radar)
    assert [t.get_text() for t in drawn.get_xticklabels()] == \
        ["Agreement\nLin's CCC", "Errors\nMOSAE"]
    for score in (mosae, ccc):
        assert graph.output(score).equals(namespace[graph.nodes[score].name])
    assert exports(drawn) == ["figure"]
    assert thumb(drawn)["kind"] == "image" and thumb(drawn)["src"].startswith("data:image/png;base64,")


#******************************************************************#
#   another toolbox starts its form and keeps the wires it takes   #
#******************************************************************#
@needs_fsl_mrs
def test_another_toolbox_starts_its_form_and_keeps_the_wires_it_takes():
    graph = Graph()
    data, fit = graph.add("ismrm2016"), graph.add("lcm-fit")
    graph.connect(data, "spectra", fit, "data")
    graph.show(fit, "water")
    water = graph.connect(data, "water", fit, "water")
    graph.set(fit, "basis", "x")

    graph.choose(fit, 1)                               # LCModel: it takes water too
    assert graph.nodes[fit].values == {} and water in graph.edges
    graph.choose(fit, 2)                               # Osprey: no water
    assert [e.input for e in graph.edges] == ["data"] and graph.nodes[fit].shown == []


#********************************************************#
#   a step starts as its toolboxs own pipeline runs it   #
#********************************************************#
def test_a_step_starts_as_its_toolboxs_own_pipeline_runs_it():
    """FID-A's run_pressproc_auto.m phases on creatine, 2.9-3.1 ppm."""
    graph = Graph()
    data, phase = graph.add("ismrm2016"), graph.add("phasing")
    graph.connect(data, "spectra", phase, "data")

    assert graph.nodes[phase].values == {}             # FSL-MRS: its own defaults
    graph.choose(phase, 1)
    assert "fid_a.step.op_autophase(2.9, 3.1)" in graph.code(phase)[0]
    assert graph.nodes[graph.add("fid_a:op_autophase")].values == {"ppmmin": 2.9, "ppmmax": 3.1}
    assert graph.nodes[graph.add("fid_a:op_ppmref")].values == \
        {"ppmmin": 2.9, "ppmmax": 3.1, "ppmrefval": 3.027}


#**********************************************************#
#   an argument is on the block when needed or put there   #
#**********************************************************#
@needs_fsl_mrs
def test_an_argument_is_on_the_block_when_needed_or_put_there():
    graph = Graph()
    data, fit = graph.add("ismrm2016"), graph.add("lcm-fit")
    graph.connect(data, "spectra", fit, "data")
    graph.set(fit, "basis", "set.BASIS")
    names = lambda: [p.name for p in graph.ports(fit)[0]]

    assert names() == ["data", "basis"], "basis has no default; water, ppmlim, ... do"
    with pytest.raises(ValueError, match="no such port"):
        graph.connect(data, "water", fit, "water")
    graph.show(fit, "ppmlim")
    graph.show(fit, "water")
    assert names() == ["data", "basis", "water", "ppmlim"], "in the function's order"
    graph.connect(data, "water", fit, "water")
    graph.connect(graph.add("basis"), "basis", fit, "basis")   # a wire takes the form's place
    line = graph.code(fit)[0]
    assert "water=ismrm2016_water" in line and "basis=basis" in line

    graph.nodes[fit].made = {"fit": 1}               # as if it had run
    graph.show(fit, "water", False)                    # off the block, its wire with it
    assert names() == ["data", "basis", "ppmlim"] and graph.nodes[fit].made is None
    assert "water" not in graph.code(fit)[0]


#**************************************#
#   removing a block takes its wires   #
#**************************************#
def test_removing_a_block_takes_its_wires():
    graph = Graph()
    data, step = graph.add("ismrm2016"), graph.add("averaging")
    graph.connect(data, "spectra", step, "data")

    graph.remove(data)

    assert list(graph.nodes) == [step] and graph.edges == []


#***********#
#   names   #
#***********#
def test_a_block_is_named_as_python_allows():
    graph = Graph()

    assert [graph.nodes[graph.add(k)].name for k in
            ("averaging", "averaging", "fsl_mrs:fit", "simulation")] == \
        ["averaging", "averaging_2", "fit", "simulation"]
    assert graph.nodes[graph.add("fsl_mrs:average")].name == "average"


#**********#
#   save   #
#**********#
@needs_fsl_mrs
def test_a_saved_graph_comes_back_the_same(tmp_path):
    graph = Graph()
    data, step = graph.add("ismrm2016", (10, 20)), graph.add("zero-filling")
    graph.connect(data, "spectra", step, "data")
    graph.set(step, "npoints", (4096, 1.5))
    graph.save(tmp_path / "g.json")

    again = Graph.load(tmp_path / "g.json")

    assert again.script() == graph.script()
    assert again.nodes[step].values == {"npoints": (4096, 1.5)}, "a tuple stays a tuple"
    assert again.nodes[data].position == (10, 20)
    assert again.nodes[again.add("averaging")].id == "n3"
    with pytest.raises(ValueError, match="not a saved graph"):
        Graph.from_dict(json.loads('{"format": "x"}'))


#*******************************************************#
#   a saved graph keeps its toolboxes wires and texts   #
#*******************************************************#
def test_a_saved_graph_keeps_its_toolboxes_wires_and_texts(tmp_path):
    graph = Graph()
    data, fit, read = graph.add("ismrm2016"), graph.add("lcm-fit"), graph.add("load")
    graph.choose(fit, 1)                                           # LCModel
    graph.set(fit, "basis", "a 'quoted' path.basis")
    graph.show(fit, "water")
    graph.connect(data, "water", fit, "water")
    graph.nodes[read].found = ["metab", "wref"]
    graph.save(tmp_path / "g.json")

    again = Graph.load(tmp_path / "g.json")

    node = again.nodes[fit]
    assert (node.option, node.values) == (1, {"basis": "a 'quoted' path.basis"})
    assert again.edges == graph.edges and again.nodes[read].found == ["metab", "wref"]
    assert node.shown == ["water"]


#************************************************************#
#   a saved graph that is not one mrsuite wrote is refused   #
#************************************************************#
@pytest.mark.parametrize("change", [
    lambda n, e: n[1].update(name="import os; os.system('x'); snr"),   # code for a name
    lambda n, e: n[1].update(block="fsl_mrs:average(); import os"),   # code for a block
    lambda n, e: n[1].update(block="fid_a:_bridge.octave.eval"),      # what a bridge holds
    lambda n, e: n[1].update(block="fid_a:op_ppmref.__globals__"),    # what a step holds
    lambda n, e: n[1].update(values={"ok; import os": "1"}),           # code for an argument
    lambda n, e: n[1].update(values={"x": "2"} and {"x": 2}),          # not Python text
    lambda n, e: e.append(["n1", "truth", "n2", "data"]),              # a wire that won't fit
    lambda n, e: n[1].update(name=n[0]["name"]),                      # two blocks, one name
])
def test_a_saved_graph_that_is_not_one_mrsuite_wrote_is_refused(change):
    graph = Graph()
    graph.connect(graph.add("ismrm2016"), "spectra", graph.add("snr"), "data")
    saved = graph.to_dict()
    change(saved["nodes"], saved["edges"])

    with pytest.raises(ValueError, match="not a graph MRSuite can read"):
        Graph.from_dict(saved)


#*****************************************************#
#   a value python text cannot give back is refused   #
#*****************************************************#
@pytest.mark.parametrize("value", [float("inf"), float("nan"), ..., {"a": float("-inf")}])
def test_a_value_python_text_cannot_give_back_is_refused(value):
    graph = Graph()

    with pytest.raises(ValueError, match="cannot be written"):
        graph.set(graph.add("zero-filling"), "npoints", value)


#***************************************************************#
#   a further argument named as a python keyword is spelt out   #
#***************************************************************#
@needs_fsl_mrs
def test_a_further_argument_named_as_a_python_keyword_is_spelt_out():
    graph = Graph()
    data, step = graph.add("ismrm2016"), graph.add("fsl_mrs:average")
    graph.connect(data, "spectra", step, "data")
    graph.set(step, catalog.MORE, {"lambda": 1, "ok": 2})

    line = graph.code(step)[0]
    assert "ok=2" in line and "**{'lambda': 1}" in line
    compile(line, "<line>", "exec")


#************#
#   export   #
#************#
@needs_challenge
def test_what_a_block_made_is_written_out(graph, tmp_path):
    graph.run()

    assert len(export(graph.output("n2"), tmp_path, "broadened", "spectra")) == 2
    assert export(graph.output("n2"), tmp_path, "broadened", "figure")[0].exists()
    assert export(graph.output("n3"), tmp_path, "fit", "results")[0].exists()
    with pytest.raises(ValueError, match="cannot be written out as results"):
        export(graph.output("n2"), tmp_path, "broadened", "results")


#************#
#   thumbs   #
#************#
@needs_challenge
def test_thumbnails_show_a_spectrum_and_a_fit(graph):
    """A fit is drawn as its curve and baseline over the data, the residual beneath; a
    model's result, which keeps no curves, as its largest concentrations; each says what it
    is, and how it came about is told from the history."""
    from mrsuite.core.result import FitResult

    graph.run()
    line, drawn = thumb(graph.output("n1")), thumb(graph.output("n3"))
    bars = thumb([FitResult(method="mrsuite:MLP", metabolites=["NAA", "Cr"],
                            concentrations={"raw": {"NAA": 2.0, "Cr": 1.0}})])

    assert line["kind"] == "spectra" and 0 <= min(line["line"]) and max(line["line"]) == 1
    assert line["faint"] == [] and line["label"] == "2 spectra"
    assert drawn["kind"] == "fit" and max(drawn["data"]) == 1 and min(drawn["data"]) >= 0.3
    assert drawn["label"].startswith("2 fits · ")
    assert len(drawn["fit"]) == len(drawn["data"]) == len(drawn["baseline"]) == len(drawn["residual"])
    assert max(drawn["fit"]) > 0.6 and max(drawn["residual"]) <= 0.3, "the residual beneath"
    assert bars["kind"] == "bars" and bars["labels"] == ["NAA", "Cr"] and bars["y"] == [1, 0.5]
    assert bars["label"] == "1 fit · MLP"
    assert "FSL-MRS" in applied(graph.output("n2")) and applied(graph.output("n3")).count(":") == 1
    assert applied(3) == ""


#*************************************************#
#   thumbnails of transients numbers and scores   #
#*************************************************#
def test_thumbnails_of_transients_numbers_and_scores():
    """Transients are drawn stacked, each above the one before; numbers and a score table
    as bars, the table's pooled values by method."""
    import pandas as pd
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from nifti_mrs_plus import NIfTI_MRS_Plus

    t, sf = np.arange(2048) * 2.5e-4, 123.2
    fid = np.exp(2j * np.pi * (2.0 - 4.65) * sf * t - t / 0.05)
    dyn = np.stack([fid, fid], axis=-1).reshape(1, 1, 1, -1, 2)
    spectrum = gen_nifti_mrs(dyn, 2.5e-4, sf, dim_tags=["DIM_DYN", None, None])

    waterfall = thumb(NIfTI_MRS_Plus([spectrum]))
    numbers = thumb([3.0, 1.5, np.nan])
    scores = thumb(pd.DataFrame({"method": ["a", "b", "a"], "metric": ["mae"] * 3,
                                 "metabolite": ["all", "all", "NAA"], "score": [1.0, 0.5, 9.0]}))

    assert waterfall["kind"] == "spectra" and waterfall["line"] is None
    assert waterfall["label"] == "1 spectrum · 2 transients" and len(waterfall["faint"]) == 2
    assert np.mean(waterfall["faint"][1]) > np.mean(waterfall["faint"][0]), "stacked"
    assert numbers == {"kind": "bars", "y": [1, 0.5], "labels": [],
                       "label": "3 values · median 2.25"}
    assert scores == {"kind": "bars", "y": [1, 0.5], "labels": ["a", "b"], "label": "mae"}


#************#
#   traces   #
#************#
def test_a_spectrum_is_drawn_on_its_ppm_axis():
    if not challenge2016.BASIS.exists():
        pytest.skip("challenge submodule not checked out")
    data, _, _ = challenge2016.load(1)
    ppm, ys, _ = traces(data.list()[0])
    window = (ppm > 1.8) & (ppm < 2.2)

    assert ppm[window][np.argmax(ys[0][window])] == pytest.approx(2.01, abs=0.02)   # NAA


#******************************************************#
#   a spectrum is drawn about its nucleus own centre   #
#******************************************************#
def test_a_spectrum_is_drawn_about_its_nucleus_own_centre():
    from nifti_mrs.create_nmrs import gen_nifti_mrs

    t = np.arange(1024) * 2e-4
    spectrum = gen_nifti_mrs(np.exp(-t / 0.05 + 0j).reshape(1, 1, 1, -1), 2e-4, 49.9, nucleus="31P")
    ppm, ys, _ = traces(spectrum)

    assert ppm[np.argmax(ys[0])] == pytest.approx(0.0, abs=0.1)


#****************************************************************************#
#   coils and averages are drawn apart one dimension at a time and stacked   #
#****************************************************************************#
def test_coils_and_averages_are_drawn_apart_one_dimension_at_a_time_and_stacked():
    """Spread by coil, each trace is that coil's mean over its averages; by average, coil 0's
    averages; stacked, each sits a share of the largest amplitude above the one before."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs

    t = np.arange(512) * 2.5e-4
    base = np.exp(2j * np.pi * (2.0 - 4.65) * 123.2 * t - t / 0.05)
    fids = np.stack([np.stack([(c + 1) * (a + 1) * base for a in range(3)], -1)   # coil, avg
                     for c in range(2)], -1).reshape(1, 1, 1, -1, 3, 2)
    fids = np.moveaxis(fids, 4, 5)                                          # (coil, average)
    spectrum = gen_nifti_mrs(fids, 2.5e-4, 123.2, dim_tags=["DIM_COIL", "DIM_DYN", None])
    one = lambda fid: np.fft.fftshift(np.fft.fft(fid)).real

    ppm, ys, labels = traces(spectrum)
    assert labels == ["coil 0", "coil 1"]
    assert np.allclose(ys[1], one(2 * 2 * base)), "coil 1, averaged over (1+2+3)/3 = 2"

    _, ys, labels = traces(spectrum, spread="DIM_DYN")
    assert labels == ["dyn 0", "dyn 1", "dyn 2"]
    assert np.allclose(ys[2], one(3 * base)), "average 2 of coil 0"

    _, flat, _ = traces(spectrum, spread="DIM_DYN")
    _, stacked, _ = traces(spectrum, spread="DIM_DYN", stack=0.5)
    step = 0.5 * max(np.abs(y).max() for y in flat)
    assert np.allclose(stacked[2] - flat[2], 2 * step) and np.allclose(stacked[0], flat[0])


#***************************************************************#
#   a dimension named in the header labels its traces by name   #
#***************************************************************#
def test_a_dimension_named_in_the_header_labels_its_traces_by_name():
    """WAND's components come with their names in the dimension's header."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs

    fids = np.ones((1, 1, 1, 64, 3), dtype=complex)
    spectrum = gen_nifti_mrs(fids, 2.5e-4, 123.2, dim_tags=["DIM_USER_0", None, None])
    spectrum.set_dim_tag("DIM_USER_0", "DIM_USER_0", header={
        "Component": {"Value": ["NAA", "baseline", "artifacts"], "Description": "parts"}})

    _, _, labels = traces(spectrum)
    assert labels == ["NAA", "baseline", "artifacts"]


#***************************************#
#   a thumbnail shows from half a ppm   #
#***************************************#
def test_a_thumbnail_shows_from_half_a_ppm():
    """A large peak at 0.35 ppm stays out of the picture; one at 2 ppm sits where 0.5-4.2
    ppm, falling, puts it."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from nifti_mrs_plus import NIfTI_MRS_Plus

    t, sf = np.arange(2048) * 2.5e-4, 123.2
    fid = sum(a * np.exp(2j * np.pi * (p - 4.65) * sf * t - t / 0.05) for a, p in
              [(10, 0.35), (1, 2.0)])
    spectrum = gen_nifti_mrs(fid.reshape(1, 1, 1, -1), 2.5e-4, sf)
    ppm, ys, _ = traces(spectrum)
    assert ppm[np.argmax(ys[0])] == pytest.approx(0.35, abs=0.02)

    y = thumb(NIfTI_MRS_Plus([spectrum]))["line"]

    assert np.argmax(y) / len(y) == pytest.approx((4.2 - 2.0) / (4.2 - 0.5), abs=0.02)


#*******************************************#
#   a pulse sequence shows as its diagram   #
#*******************************************#
def test_a_pulse_sequence_shows_as_its_diagram():
    pytest.importorskip("mrsandbox")
    from mrsuite.simulators import mrsandbox

    picture = thumb(mrsandbox.sequence("slaser", te_s=0.030))

    assert picture["kind"] == "image" and picture["src"].startswith("data:image/png;base64,")
    assert picture["label"].startswith("SemiLaser")


#*********************************************************#
#   a thumbnail of a water reference reaches to six ppm   #
#*********************************************************#
def test_a_thumbnail_of_a_water_reference_reaches_to_six_ppm():
    """The water at 4.65 ppm towers over the metabolites: the picture widens to 6 ppm, so
    the peak is in it rather than its tail alone."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from nifti_mrs_plus import NIfTI_MRS_Plus

    t, sf = np.arange(2048) * 2.5e-4, 123.2
    fid = sum(a * np.exp(2j * np.pi * (p - 4.65) * sf * t - t / 0.05) for a, p in
              [(100, 4.65), (1, 2.0)])
    water = gen_nifti_mrs(fid.reshape(1, 1, 1, -1), 2.5e-4, sf)

    y = thumb(NIfTI_MRS_Plus([water]))["line"]
    assert np.argmax(y) / len(y) == pytest.approx((6.0 - 4.65) / (6.0 - 0.5), abs=0.02)

    water.add_hdr_field("WaterSuppressed", True)       # a suppressed scan with residual water
    y = thumb(NIfTI_MRS_Plus([water]))["line"]
    assert np.argmax(y) / len(y) == pytest.approx((4.2 - 2.0) / (4.2 - 0.5), abs=0.02)


#*************************************************#
#   a thumbnail of raw coils is their magnitude   #
#*************************************************#
def test_a_thumbnail_of_raw_coils_is_their_magnitude():
    """Two coils in opposite phase: their real parts cancel, their magnitudes show the peak,
    each coil faint and their combination on top; one spectrum, with no coils or averages
    left, is drawn by its real part (a dispersive one goes below zero)."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from nifti_mrs_plus import NIfTI_MRS_Plus

    t, sf = np.arange(2048) * 2.5e-4, 123.2
    fid = np.exp(2j * np.pi * (2.0 - 4.65) * sf * t - t / 0.05)
    coils = np.stack([fid, -fid], axis=-1).reshape(1, 1, 1, -1, 2)
    raw = gen_nifti_mrs(coils, 2.5e-4, sf, dim_tags=["DIM_COIL", None, None])
    one = gen_nifti_mrs((1j * fid).reshape(1, 1, 1, -1), 2.5e-4, sf)

    picture = thumb(NIfTI_MRS_Plus([raw]))
    y = picture["line"]
    assert np.argmax(y) / len(y) == pytest.approx((4.2 - 2.0) / (4.2 - 0.5), abs=0.02)
    assert len(picture["faint"]) == 2 and picture["label"] == "1 spectrum · 2 coils"
    assert max(picture["faint"][0]) == max(picture["faint"][1]) == 1, "the coils at their scale"
    _, cancelled, _ = traces(raw)
    assert np.abs(np.mean(cancelled, axis=0)).max() < 1e-9, "real parts cancel"
    assert traces(one)[1][0].min() < 0 < traces(one)[1][0].max(), "one spectrum: real part"


#*************#
#   needing   #
#*************#
def needing(key: str):
    """A call block as a test case, skipped where what it imports is not installed."""
    marks = [mark for mark, module in ((needs_mrsvalidate, "mrsvalidate"),
                                       (needs_fsl_mrs, "fsl_mrs"))
             if any(module in i for i in blocks.BLOCKS[key].imports)]
    return pytest.param(key, marks=marks)


#****************#
#   call lines   #
#****************#
@pytest.mark.parametrize("key", [needing(k) for k, b in blocks.BLOCKS.items()
                                 if b.call and k != "load"])
def test_a_call_blocks_line_fits_its_function(key):
    """Every field and input given, the line binds to the function it calls."""
    import ast
    import inspect

    graph = Graph()
    b = blocks.BLOCKS[key]
    space = {}
    exec("\n".join(b.imports), space)
    function = eval(b.call, space)
    id = graph.add(key)
    for f in b.fields:
        graph.set(id, f.name, f.choices[0] if f.choices else 1)
    for p in b.inputs:
        key, output = {blocks.RESULTS: ("lcm-fit", "out"), blocks.BASIS: ("basis", "basis"),
                       blocks.SPECTRA: ("ismrm2016", "spectra"),
                       blocks.SCORES: ("errors", "scores"),
                       blocks.SEQUENCE: ("seq-press", "sequence"),
                       blocks.TABLE: ("specvis-table", "table")}.get(p.kind, ("ismrm2016", "truth"))
        graph.connect(graph.add(key), output, id, p.name)

    call = ast.parse(graph.code(id)[0]).body[0].value
    inspect.signature(function).bind(*call.args, **{k.arg: k.value for k in call.keywords})


#*******************#
#   osprey's glcm   #
#*******************#
def test_ospreys_glcm_is_a_linear_combination_fit():
    """The gLCM joins the fitters of the linear-combination block, labelled as Osprey's."""
    assert ("osprey_glcm", "fit") in blocks.BLOCKS["lcm-fit"].options
    assert blocks.label(("osprey_glcm", "fit")) == "Osprey gLCM · fit"


#**********************#
#   osprey on a grid   #
#**********************#
def test_an_osprey_mrsi_fit_is_a_call_with_the_grid_and_the_basis():
    """The block writes osprey.fit_mrsi with what it is wired and set, and its two outputs
    are the fits and their indices, as the FSL-MRS one's are."""
    graph = Graph()
    fit = graph.add("osprey-mrsi-fit")
    graph.connect(graph.add("ismrm2016"), "spectra", fit, "spectra")
    graph.connect(graph.add("basis"), "basis", fit, "basis")

    code = graph.code(fit)[0]
    assert "osprey.fit_mrsi(" in code and "mask" not in code and "workers" not in code
    graph.set(fit, "workers", 4)
    assert "workers=4" in graph.code(fit)[0]
    assert [p.name for p in blocks.BLOCKS["osprey-mrsi-fit"].outputs] == ["results", "index"]


#**********************************************#
#   an osprey job starts with a sub spectrum   #
#**********************************************#
def test_an_osprey_job_starts_with_a_sub_spectrum():
    """The block's form starts with sub-spectrum A, so its fits come out as a list to wire
    on rather than run_job's dicts; another is set as any field is."""
    graph = Graph()
    job = graph.add("osprey-job")
    graph.set(job, "job", "job.m")

    assert graph.code(job)[0].endswith("osprey.run_job('job.m', subspectrum='A')")
    graph.set(job, "subspectrum", "diff1")
    assert graph.code(job)[0].endswith("osprey.run_job('job.m', subspectrum='diff1')")


#*************#
#   no mask   #
#*************#
def test_an_mrsi_fit_runs_on_every_voxel_without_a_mask():
    """The mask is fit_mrsi's own choice, every voxel without one, and a grid that comes
    with none (a simulated scan) is fitted all the same."""
    graph = Graph()
    fit = graph.add("mrsi-fit")
    graph.connect(graph.add("ismrm2016"), "spectra", fit, "spectra")
    graph.connect(graph.add("basis"), "basis", fit, "basis")

    assert "mask" not in graph.code(fit)[0]
    graph.set(fit, catalog.MORE, {"internal_ref": ["Cr"]})   # and what its form does not name
    assert "internal_ref=['Cr']" in graph.code(fit)[0]


#**************#
#   defaults   #
#**************#
@pytest.mark.parametrize("key", [needing(k) for k, b in blocks.BLOCKS.items() if b.call])
def test_a_call_blocks_stated_default_is_its_functions(key):
    """What a field shows unset is what the call does unset: the block writes no argument.
    A field shown empty is one the call needs, or takes as None."""
    import inspect

    b = blocks.BLOCKS[key]
    space = {}
    exec("\n".join(b.imports), space)
    if b.call == "mrsandbox.sequence":          # the sequence's own, over SEQUENCES' timings
        from mrsuite.simulators import mrsandbox
        name, timings = mrsandbox.SEQUENCES[eval(b.fixed["kind"])]
        built = inspect.signature(getattr(mrsandbox._mrsandbox(), name)).parameters
        unset = {n: timings.get(n, p.default) for n, p in built.items()}
    else:
        unset = {n: p.default for n, p in inspect.signature(eval(b.call, space)).parameters.items()}
    for f in b.fields:
        if f.default == "":
            assert unset[f.name] in (inspect.Parameter.empty, None), f.name
        else:
            shown, default = eval(f.default), unset[f.name]
            assert (list(shown) if isinstance(shown, tuple) else shown) == \
                (list(default) if isinstance(default, tuple) else default), f.name


#***********#
#   kinds   #
#***********#
def test_what_flows_meets_only_what_takes_it():
    graph = Graph()
    simulated, score = graph.add("simulation"), graph.add("errors")
    wand, mlp, averaging = graph.add("wand"), graph.add("mlp"), graph.add("averaging")

    with pytest.raises(ValueError, match="cannot go into"):        # MRS-Sim's own truth
        graph.connect(simulated, "truth", score, "truth")
    graph.connect(wand, "out", averaging, "data")                   # WAND processes
    graph.connect(mlp, "out", score, "methods")                     # an MLP fits
    with pytest.raises(ValueError, match="cannot go into"):
        graph.connect(mlp, "out", averaging, "data")
    press, scan = graph.add("seq-press"), graph.add("mrsandbox-scan")
    graph.show(scan, "sequence")                       # on the block, as any defaulted argument
    graph.connect(press, "sequence", scan, "sequence")              # a sequence is played
    with pytest.raises(ValueError, match="cannot go into"):
        graph.connect(simulated, "truth", scan, "sequence")


#************#
#   models   #
#************#
def test_a_model_block_loads_its_checkpoint_and_runs_it_as_a_step_with_its_options():
    graph = Graph()
    data, wand, mlp = graph.add("ismrm2016"), graph.add("wand"), graph.add("mlp")
    graph.connect(data, "spectra", wand, "data")
    graph.connect(wand, "out", mlp, "data")

    # as added, each runs: WAND with its one checkpoint, QuantMLP with the supervised one
    assert "models.load('MRSuite/wand-ismrm2016').step()" in graph.code(wand)[0]
    assert graph.nodes[mlp].values["checkpoint"] == "MRSuite/mlp-supervised-7t-slaser"
    graph.set(wand, "checkpoint", None)
    with pytest.raises(ValueError, match="choose a checkpoint"):
        graph.code(wand)
    graph.set(wand, "checkpoint", "MRSuite/wand-ismrm2016")
    graph.set(wand, "remove", ["artifacts"])
    assert graph.code(wand)[0] == ("wand_ismrm2016 = Pipeline([models.load('MRSuite/"
                                   "wand-ismrm2016').step(remove=['artifacts'])])"
                                   ".run(ismrm2016_spectra)")
    assert graph.code(mlp)[0] == ("mlp_supervised_7t_slaser = Pipeline([models.load('MRSuite/"
                                  "mlp-supervised-7t-slaser').step()]).run(wand_ismrm2016)")
    assert "from mrsuite import models" in graph.code(mlp)[1]


#*************************************************************************#
#   a model block without checkpoints loads the one its class publishes   #
#*************************************************************************#
def test_a_model_block_without_checkpoints_loads_the_one_its_class_publishes():
    graph = Graph()
    data, vae = graph.add("ismrm2016"), graph.add("vae-mrs")
    graph.connect(data, "spectra", vae, "data")
    graph.set(vae, "method", "interpolation")
    graph.set(vae, "samples", 9)

    assert graph.code(vae)[0] == ("vae_mrs = Pipeline([models.VAEMRS.published().step("
                                  "method='interpolation', samples=9)]).run(ismrm2016_spectra)")
    assert "from mrsuite import models" in graph.code(vae)[1]


#******************************************************************#
#   a model block gives its class what its published is asked by   #
#******************************************************************#
def test_a_model_block_gives_its_class_what_its_published_is_asked_by():
    graph = Graph()
    data, qmrs = graph.add("big-gaba"), graph.add("q-mrs")
    graph.connect(data, "spectra", qmrs, "data")

    assert graph.code(qmrs)[0] == ("q_mrs = Pipeline([models.QMRS.published('GE').step()])"
                                   ".run(big_gaba_)")
    graph.set(qmrs, "vendor", "Philips")
    assert "models.QMRS.published('Philips').step()" in graph.code(qmrs)[0]
    graph.set(qmrs, "vendor", None)
    with pytest.raises(ValueError, match="q_mrs: set vendor"):
        graph.code(qmrs)
    oov = graph.add("oov")
    graph.connect(data, "spectra", oov, "data")
    graph.set(oov, "echo", True)
    assert graph.code(oov)[0] == ("oov = Pipeline([models.OOV.published('prediction').step("
                                  "echo=True)]).run(big_gaba_)")
    mrsnet = graph.add("mrsnet")
    graph.connect(data, "spectra", mrsnet, "data")
    graph.set(mrsnet, "regime", "augmented")
    assert graph.code(mrsnet)[0] == ("mrsnet = Pipeline([models.MRSNet.published('QNet', "
                                     "'augmented').step()]).run(big_gaba_)")


#*********************************************************#
#   resample is a step of mrsuite's among the toolboxes   #
#*********************************************************#
def test_resample_is_a_step_of_mrsuites_among_the_toolboxes():
    """MRSuite's resample is an option of the resampling block, with its own form, and
    its line calls it on the data; the scan it makes is on the grid asked for."""
    graph = Graph()
    data, step = graph.add("big-gaba"), graph.add("time-shift")
    graph.connect(data, "spectra", step, "data")
    option = ("mrsuite.models", "resample")
    graph.choose(step, blocks.BLOCKS["time-shift"].options.index(option))
    for name, value in (("points", 4096), ("bandwidth", 4000.0), ("centre", 4.7)):
        graph.set(step, name, value)

    assert blocks.label(option) == "MRSuite · resample"
    assert [f.name for f in graph.fields(step)][:3] == ["points", "bandwidth", "centre"]
    assert graph.code(step) == (
        "time_shift = models.resample(big_gaba_, points=4096, bandwidth=4000.0, centre=4.7)",
        {"from mrsuite import models"}, ["time_shift"])


#****************#
#   invalidate   #
#****************#
def test_a_change_drops_what_every_block_after_it_made():
    graph = Graph()
    data, step, snr, other = (graph.add(k) for k in ("ismrm2016", "averaging", "snr",
                                                       "ismrm2016"))
    graph.connect(data, "spectra", step, "data")
    graph.connect(step, "out", snr, "data")
    for k in (data, step, snr, other):
        graph.nodes[k].made = {}

    graph.set(data, "n", 1)
    assert [graph.nodes[k].made for k in (data, step, snr)] == [None] * 3
    assert graph.nodes[other].made == {}
    with pytest.raises(ValueError, match="loop"):
        graph.connect(snr, "out", step, "data")
    graph.nodes[snr].made = {}
    graph.disconnect(graph.edges[-1])
    assert graph.nodes[snr].made is None, "a wire gone drops what it fed"
    graph.nodes[snr].made = {}
    graph.connect(other, "spectra", snr, "data")
    assert graph.nodes[snr].made is None, "a wire new drops it too"


#************#
#   traces   #
#************#
def test_traces_keep_each_voxel_apart():
    from nifti_mrs.create_nmrs import gen_nifti_mrs

    fids = np.zeros((2, 1, 1, 64), complex)
    fids[1, 0, 0] = np.exp(2j * np.pi * 0.1 * np.arange(64))       # one line, voxel 1 only
    spectrum = gen_nifti_mrs(fids, 1 / 2000, 123.2)

    _, ys, _ = traces(spectrum)

    assert len(ys) == 2 and np.abs(ys[0]).max() == 0 and np.abs(ys[1]).max() > 0


#***********#
#   brief   #
#***********#
def test_an_error_is_said_in_one_line():
    told = RuntimeError("spec2nii failed:\nTraceback (most recent call last):\n  File \"x\", "
                        "line 1\nValueError: no such dimension")

    assert brief(told) == "RuntimeError: spec2nii failed: ValueError: no such dimension"
    octave = RuntimeError("Octave evaluation error:\nerror: Receivers combined!\nerror: called")
    assert brief(octave) == "RuntimeError: Octave evaluation error: error: Receivers combined!"
    assert brief(ValueError("x" * 500)).endswith("…") and len(brief(ValueError("x" * 500))) == 240


#************#
#   asking   #
#************#
def test_drawing_never_waits_on_a_toolbox_and_one_that_fails_is_asked_once(monkeypatch):
    """Asking a toolbox can take seconds (R, MRSpecLAB), and one not installed fails each
    time: the canvas draws without asking, and a failure is kept."""
    asked = []

    def module(bridge):
        asked.append(bridge)
        raise RuntimeError(f"{bridge} is not installed here")

    monkeypatch.setattr(catalog, "_ABOUT", {})
    monkeypatch.setattr(catalog, "module", module)
    graph = Graph()
    step = graph.add("averaging")

    assert [p.name for p in graph.ports(step)[0]] == ["data"] and asked == []
    graph.ask(step)
    graph.ask(step)
    graph.ports(step)
    assert asked == ["fsl_mrs"], "asked once, its failure kept"

    import traceback
    depths = []
    for _ in range(3):                         # each drawing asks again
        with pytest.raises(RuntimeError) as err:
            catalog.about(*next(iter(catalog._ABOUT)))
        depths.append(len(traceback.extract_tb(err.value.__traceback__)))
    assert depths[0] == depths[-1], "a kept failure's traceback does not grow with each ask"


#***************#
#   on blocks   #
#***************#
@needs_fsl_mrs
def test_a_block_shows_each_argument_left_unwired_and_no_more_than_once():
    pytest.importorskip("nicegui")
    from mrsuite.gui.canvas import view

    graph = Graph()
    data, fit = graph.add("ismrm2016"), graph.add("lcm-fit")
    graph.connect(data, "spectra", fit, "data")
    graph.set(fit, "ppmlim", (1, 3))
    shown = lambda: {p["name"]: p["value"] for p in view(graph, None, {})[0][1]["data"]["inputs"]}

    assert "ppmlim" not in shown(), "set in the form, but not put on the block"
    graph.show(fit, "ppmlim")
    graph.show(fit, "water")
    assert shown()["ppmlim"] == "(1, 3)" and shown()["water"] == "None"
    graph.connect(data, "water", fit, "ppmlim")
    assert shown()["ppmlim"] == "", "a wire gives it, not the form"
    graph.set(fit, catalog.MORE, {"ppmlim": (0, 4)})
    with pytest.raises(ValueError, match="ppmlim is set in its own field or by wire"):
        graph.code(fit)


#**********************************************************#
#   how many outputs octave gives is not a blocks to set   #
#**********************************************************#
def test_how_many_outputs_octave_gives_is_not_a_blocks_to_set():
    names = [f.name for f in catalog.fields(catalog.about("fid_a", "op_getSNR")[0])]

    assert "nout" not in names and names[0] == "NAAppmmin"


#***********#
#   names   #
#***********#
def test_a_block_is_named_after_what_it_does():
    """A fit after its toolbox, renamed when another is chosen; a model after its checkpoint,
    the one it starts with too; the rest after their block; never a name twice."""
    graph = Graph()
    fit, again = graph.add("lcm-fit"), graph.add("lcm-fit")
    wand, averaging = graph.add("wand"), graph.add("averaging")
    assert [graph.nodes[k].name for k in (fit, again, wand, averaging)] == \
        ["fsl_mrs_fit", "fsl_mrs_fit_2", "wand_ismrm2016", "averaging"]

    graph.choose(again, 1)                                    # LCModel
    graph.set(wand, "checkpoint", None)
    assert [graph.nodes[k].name for k in (again, wand)] == ["lcmodel_fit", "wand"]
    graph.choose(fit, 1)
    assert graph.nodes[fit].name == "lcmodel_fit_2"


#**********************************************************#
#   a model is named after its checkpoint digits and all   #
#**********************************************************#
def test_a_model_is_named_after_its_checkpoint_digits_and_all():
    graph = Graph()
    wand = graph.add("wand")

    graph.set(wand, "checkpoint", "me/wand-run1")
    graph.set(wand, "checkpoint", "me/wand-run2")
    assert graph.nodes[wand].name == "wand_run2", "a digit of its own is no number added"


#**********************************************************#
#   a checkpoint ending in a slash names its model still   #
#**********************************************************#
def test_a_checkpoint_ending_in_a_slash_names_its_model_still():
    graph = Graph()
    wand = graph.add("wand")

    graph.set(wand, "checkpoint", "me/wand-run/")
    assert graph.nodes[wand].name == "wand_run"
    graph.set(wand, "checkpoint", "/")
    assert graph.nodes[wand].name == "wand"


#*****************#
#   empty radar   #
#*****************#
@needs_mrsvalidate
def test_a_radar_with_nothing_wired_in_draws_empty_and_fills_as_scores_come():
    graph = Graph()
    radar = graph.add("radar")

    assert "plot_scores({})" in graph.code(radar)[0]
    graph.run()
    assert "No scores yet" in graph.output(radar, "figure").get_title()


#****************#
#   categories   #
#****************#
@needs_fsl_mrs
def test_every_toolbox_function_lands_in_a_tab_by_where_its_toolbox_keeps_it(monkeypatch):
    """Curated blocks keep their group; FID-A's and Osprey's folders, spant's prefixes and a
    bridge's steps tell the rest; a fit is a fit; what nothing says is other."""
    if not (externals.path("fid-a") / "processingTools").is_dir():
        pytest.skip("FID-A not fetched")
    fida, osprey = blocks.categories("fid_a"), blocks.categories("osprey")
    assert fida["op_averaging"] == "preprocess" and fida["io_loadspec_twix"] == "data"
    assert fida["sim_press"] == "simulate" and fida["run_pressproc"] == "other"
    assert fida["addphase"] == "other", "a helper beside the op_ steps"
    assert osprey["loadRefScan"] == "data" and osprey["osp_CrChoReferencing"] == "preprocess"
    assert osprey["osp_editControlParameters"] == "fit"
    assert osprey["osp_importfile_ph0ph1_Tarquin"] == "evaluate"
    assert not {"OspreyJob", "OspreyLoad", "OspreyQuantify", "OspreyGUI", "RunOspreyJob",
                "CreateOspreyJob_app", "osp_plotFit", "osp_LoadTwix",
                "exportQuant"} & set(osprey), "a job file or MRSCont: no block runs it"
    assert not {"osp_onSave", "osp_onGit", "uipickfiles"} & set(osprey), "Osprey's GUI's own"
    assert "fit_OspreyParamsToModel" in osprey, "a spectrum's, so kept"

    fsl = blocks.categories("fsl_mrs")
    assert fsl["fit"] == "fit" and fsl["align"] == "preprocess" and fsl["apodize"] == "preprocess"
    assert fsl["first_index"] == "other", "a helper, not a step"

    monkeypatch.setattr(catalog, "folders", lambda bridge: {})
    monkeypatch.setattr(catalog, "functions", lambda bridge, everything=False:
                        ["fit", "read_ima", "sim_basis", "fit_mrs", "calc_spec_snr", "lb",
                         "Npts"] if everything else ["lb", "Npts"])
    spant = blocks.categories("spant")
    assert spant == {"fit": "fit", "read_ima": "data", "sim_basis": "simulate", "fit_mrs": "fit",
                     "calc_spec_snr": "evaluate", "lb": "preprocess", "Npts": "preprocess"}


#**************************************#
#   every augmentrum module augments   #
#**************************************#
def test_every_augmentrum_module_augments():
    pytest.importorskip("augmentrum")
    found = blocks.categories("augmentrum")
    assert found and set(found.values()) == {"augment"}, found
    assert all(b.step for b in blocks.BLOCKS.values() if b.group == "augment")


#************************************************************#
#   a slice previews as a map and comes apart in the graph   #
#************************************************************#
def test_a_slice_previews_as_a_map_and_comes_apart_in_the_graph():
    pytest.importorskip("mrsandbox")
    graph = Graph()
    scan = graph.add("mrsandbox-mrsi")
    graph.set(scan, "matrix", (4, 4))
    graph.set(scan, "points", 256)
    graph.set(scan, "imperfections", False)
    apart = graph.add("voxels")
    graph.connect(scan, "spectra", apart, "spectra")
    graph.run()
    picture = thumb(graph.output(scan, "spectra"))
    assert picture["kind"] == "image" and picture["label"].startswith("4×4 voxels")
    assert len(graph.output(apart, "spectra")) == 16 and graph.output(apart, "index").shape == (16, 3)
    assert thumb(graph.output(apart, "spectra"))["kind"] == "spectra"


#********************************************************************#
#   a slice previews blank outside its mask as the fitted maps are   #
#********************************************************************#
def test_a_slice_previews_blank_outside_its_mask_as_the_fitted_maps_are():
    import base64
    import io

    from matplotlib.image import imread
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from nifti_mrs_plus import NIfTI_MRS_Plus

    t, sf = np.arange(256) * 2.5e-4, 123.2
    fid = np.exp(2j * np.pi * (2.0 - 4.65) * sf * t - t / 0.05)
    grid = gen_nifti_mrs(np.tile(fid, (4, 4, 1, 1)), 2.5e-4, sf)
    mask = np.zeros((4, 4, 1), bool)
    mask[1:3, 1:3] = True

    def alpha(picture):
        png = base64.b64decode(picture["src"].removeprefix("data:image/png;base64,"))
        return imread(io.BytesIO(png))[..., 3]

    masked, whole = alpha(thumb(NIfTI_MRS_Plus([grid]), mask=mask)), alpha(thumb(NIfTI_MRS_Plus([grid])))
    n = len(masked)
    assert masked[n // 8, n // 8] == 0 and masked[n // 2, n // 2] == 1    # a corner voxel, the middle
    assert whole[n // 8, n // 8] == 1


#******************************************************#
#   an rf pulse block runs and previews its waveform   #
#******************************************************#
@needs_octave
def test_an_rf_pulse_block_runs_and_previews_its_waveform():
    graph = Graph()
    pulse = graph.add("rf-sinc")
    graph.run()
    picture = thumb(graph.output(pulse))
    assert picture["kind"] == "image" and picture["label"].startswith("RF pulse · exc")


#********************************************************#
#   a pulse profile block simulates the pulse wired in   #
#********************************************************#
@needs_octave
def test_a_pulse_profile_block_simulates_the_pulse_wired_in():
    graph = Graph()
    pulse = graph.add("rf-sinc")
    profile = graph.add("rf-profile")
    graph.connect(pulse, "pulse", profile, "pulse")
    graph.run()
    out = graph.output(profile)
    mz = out["magnetization"][:, 2]
    assert mz[np.argmin(np.abs(out["frequency"]))] == pytest.approx(0, abs=0.02), \
        "the sinc's 90 degrees lay the resonance flat"
    assert mz[0] == pytest.approx(1, abs=0.02), "5 kHz off, the magnetization stays along z"
    picture = thumb(out)
    assert picture["kind"] == "image" and picture["label"] == "profile · 10 kHz"


#*********************************************************#
#   an augment block runs and is credited to augmentrum   #
#*********************************************************#
@needs_fsl_mrs                          # Augmentrum's pipeline imports FSL-MRS
def test_an_augment_block_runs_and_is_credited_to_augmentrum():
    pytest.importorskip("augmentrum")
    graph = Graph()
    data = graph.add("ismrm2016")
    graph.set(data, "n", 1)
    noise = graph.add("noise")
    graph.set(noise, "sigma_frac", 0.05)
    graph.set(noise, "seed", 0)
    graph.connect(data, "spectra", noise, "data")
    graph.run()
    assert "augmentrum.step.noise(" in graph.code(noise)[0]
    step = graph.output(noise).list()[0].hdr_ext["ProcessingApplied"][-1]
    assert (step["Program"], step["Method"]) == ("Augmentrum", "Noise")
    assert np.asarray(graph.output(data).list()[0][:]).std() < \
        np.asarray(graph.output(noise).list()[0][:]).std(), "noise added, the input left alone"


#***************************************************#
#   an augment block hands on the water it varied   #
#***************************************************#
@needs_fsl_mrs                          # Augmentrum's pipeline imports FSL-MRS
def test_an_augment_block_hands_on_the_water_it_varied():
    """With a water reference wired in, the block has a second output, the water as varied,
    and the script takes both; it was varied and thrown away."""
    pytest.importorskip("augmentrum")
    from nifti_mrs_plus import NIfTI_MRS_Plus
    graph = Graph()
    data = graph.add("ismrm2016")
    graph.set(data, "n", 1)
    scaled = graph.add("amplitude-scaling")
    graph.connect(data, "spectra", scaled, "data")
    graph.ask(scaled)
    assert [p.name for p in graph.ports(scaled)[1]] == ["out"], "no water, no second output"

    graph.show(scaled, "water")
    graph.connect(data, "water", scaled, "water")
    graph.run()

    assert [p.name for p in graph.ports(scaled)[1]] == ["out", "water"]
    line = graph.code(scaled)[0]
    assert line.startswith(f"{graph.nodes[scaled].name}_out, {graph.nodes[scaled].name}_water = "
                           "augmentrum.amplitude(")
    water = graph.output(scaled, "water")
    assert isinstance(water, NIfTI_MRS_Plus) and isinstance(graph.output(scaled), NIfTI_MRS_Plus)
    assert len(water) == len(graph.output(data, "water")) == 1


#*********************************************************#
#   an augment block given no water on its port says so   #
#*********************************************************#
def test_an_augment_block_given_no_water_on_its_port_says_so():
    """The second output comes with the argument on the block, wired or not; called without
    water, the augmentation hands back one batch, which the two names split: two spectra
    became one each, silently."""
    pytest.importorskip("augmentrum")
    graph = Graph()
    data = graph.add("ismrm2016")
    graph.set(data, "n", 2)
    scaled = graph.add("amplitude-scaling")
    graph.connect(data, "spectra", scaled, "data")
    graph.ask(scaled)
    graph.show(scaled, "water")

    with pytest.raises(ValueError, match="wire a water reference into water, or take it off"):
        graph.code(scaled)


#***************************************************#
#   the water on or off drops what the block made   #
#***************************************************#
@needs_fsl_mrs                          # Augmentrum's pipeline imports FSL-MRS
def test_the_water_on_or_off_drops_what_the_block_made():
    """Its outputs change names with the water, so what it made under the old ones went
    unread: every redraw raised until it ran again."""
    pytest.importorskip("augmentrum")
    graph = Graph()
    data = graph.add("ismrm2016")
    graph.set(data, "n", 1)
    scaled = graph.add("amplitude-scaling")
    graph.connect(data, "spectra", scaled, "data")
    graph.ask(scaled)
    graph.run()

    graph.show(scaled, "water")
    assert graph.output(scaled) is None and graph.output(data) is not None
    graph.connect(data, "water", scaled, "water")
    graph.run()
    graph.show(scaled, "water", on=False)
    assert graph.output(scaled) is None
