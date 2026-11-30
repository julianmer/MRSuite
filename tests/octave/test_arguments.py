####################################################################################################
#                                        test_arguments.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/11/26                                                                                #
#                                                                                                  #
# Purpose: MATLAB arguments blocks rewritten for Octave: the rewrite reads every form of a         #
#          declaration, the code it generates behaves as MATLAB's block does, FID-A's CSI tools    #
#          come out parsable and give in Octave what they give in MATLAB, and a session has the    #
#          copies ahead of the toolbox.                                                            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
import textwrap

import numpy as np
import pytest

from mrsuite import externals
from mrsuite.octave import arguments
from tests.conftest import needs_matlab, needs_octave
from tests.octave.conftest import run_matlab, run_octave

# every form of a declaration: sizes, classes, validators over several lines, a default that
# reads an earlier argument, name-value options with and without a default, a local function
# with a block of its own, and a function line ending in a semicolon
DEMO = textwrap.dedent("""
    function out = demo(a, b, c, opts);
        % the help text stays where it is
        arguments
            a (1, 1) struct
            b (1, :) double {mustBeNumeric}        % a required row
            c (1, 2) double = [b(1) 7]              % read from an earlier argument
            opts.Mode (1, :) char ...
                {mustBeMember(opts.Mode, ...
                              {'re', 'im'})} = 're'
            opts.Count (1, 1) double = 1
            opts.Column (1, 1) double = 0
            opts.Flag logical
        end
        out = struct('b', b, 'c', c, 'opts', opts, 'n', nargin, 'h', helper(3));
    end

    function y = helper(x, k)
        arguments
            x double
            k (1,1) double = 2
        end
        y = x * k;
    end
""")


#**********#
#   demo   #
#**********#
@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """The demo, rewritten, in a folder of its own."""
    folder = tmp_path_factory.mktemp("arguments")
    (folder / "demo.m").write_text(arguments.translate(DEMO))
    return folder


#*******************************************#
#   a file without a block is left alone    #
#*******************************************#
def test_a_file_without_a_block_is_left_alone():
    assert arguments.translate("function y = f(x)\n    y = x;\nend\n") is None
    assert arguments.translate("arguments = 3;\n") is None       # a variable of that name


#*************************************#
#   the rewrite reads every form      #
#*************************************#
def test_the_rewrite_reads_every_form():
    text = arguments.translate(DEMO)
    assert "function out = demo(a, b, varargin)" in text
    assert "function y = helper(x, varargin)" in text
    assert "arguments" not in text.replace(arguments.MARK, "")
    assert "mrsuite_names = {'Mode', 'Count', 'Column', 'Flag'};" in text
    assert "mustBeMember(opts.Mode, {'re', 'im'});" in text       # the continuation, joined
    assert "the help text stays" in text


#****************************************#
#   what the rewrite does not cover      #
#****************************************#
@pytest.mark.parametrize("block, why", [
    ("arguments (Repeating)\n    x double\nend", "Repeating"),
    ("arguments (Output)\n    y double\nend", "Output"),
    ("arguments\n    x double = 1\n    y double\nend", "required argument 'y' after"),
    ("arguments\n    opts.A = 1\n    y double\nend", "last parameters"),
])
def test_what_the_rewrite_does_not_cover(block, why):
    source = "function y = f(x, opts, y)\n" if "opts" in block else "function y = f(x, y)\n"
    with pytest.raises(arguments.Unsupported, match=why):
        arguments.translate(source + textwrap.indent(block, "    ") + "\n    y = x;\nend\n")


#***********************************#
#   comments and quotes are told    #
#***********************************#
def test_comments_and_quotes_are_told_apart():
    assert arguments.code("x = 'a % b'; % comment") == "x = 'a % b';"
    assert arguments.code("y = x'; % transpose") == "y = x';"
    assert arguments.code('z = "it''s"; % c') == 'z = "it''s";'
    assert arguments.code("    % only a comment") == ""


#********************************************#
#   the generated code behaves as matlab     #
#********************************************#
@needs_octave
def test_the_generated_code_behaves_as_the_block_does(demo):
    out = run_octave(f"""
        addpath('{demo}'); s = struct('k', 1);
        r1 = demo(s, [1; 2; 3]);
        r2 = demo(s, [1 2], [4 5], 'mode', 'im', 'count', true);
        r3 = demo(s, [1 2], 'Mode', 'im');
        r4 = demo(s, 1, 3);
        try, demo(s, [1 2], 'Mode', 'abs'); e1 = ''; catch err, e1 = err.message; end
        try, demo(s, [1 2], [4 5], 'Bogus', 1); e2 = ''; catch err, e2 = err.message; end
        try, demo(s, [1 2], 'Bogus', 1); e5 = ''; catch err, e5 = err.message; end
        try, demo(s, [1 2], 'Mode'); e3 = ''; catch err, e3 = err.message; end
        try, demo(1, [1 2]); e4 = ''; catch err, e4 = err.message; end
        r6 = demo(s, [1 2], [4 5], 'mod', 'im', 'COU', 5);
        try, demo(s, [1 2], [4 5], 'Co', 5); e6 = ''; catch err, e6 = err.message; end
        out = struct('b1', r1.b, 'c1', r1.c, 'mode1', r1.opts.Mode, 'count1', r1.opts.Count, ...
                     'flag1', isfield(r1.opts, 'Flag'), 'n1', r1.n, 'h', r1.h, ...
                     'c2', r2.c, 'mode2', r2.opts.Mode, 'count2', r2.opts.Count, ...
                     'count2class', class(r2.opts.Count), 'c3', r3.c, 'mode3', r3.opts.Mode, ...
                     'c4', r4.c, 'e1', e1, 'e2', e2, 'e3', e3, 'e4', e4, 'e5', e5, ...
                     'mode6', r6.opts.Mode, 'count6', r6.opts.Count, 'e6', e6);
    """)
    assert out["b1"] == [1, 2, 3] and out["c1"] == [1, 7]             # a column made a row
    assert out["mode1"] == "re" and out["count1"] == 1 and not out["flag1"]
    assert out["n1"] == 2 and out["h"] == 6                            # the local function's default
    assert out["c2"] == [4, 5] and out["mode2"] == "im"               # names, case-insensitively
    assert out["count2"] == 1 and out["count2class"] == "double"      # true cast to the class
    assert out["c3"] == [1, 7] and out["mode3"] == "im"               # a name ends the positionals
    assert out["c4"] == [3, 3]                                        # a scalar expands to (1, 2)
    assert "valid values" in out["e1"]
    assert "'Bogus' is not a name-value argument" in out["e2"]
    assert "missing its value" in out["e3"]
    assert "a must be a struct" in out["e4"]
    assert "c must be of size [1 2]" in out["e5"]      # an unknown name is taken for the positional, as in MATLAB
    assert out["mode6"] == "im" and out["count6"] == 5    # a leading part of a name, in any case
    assert "'Co' names more than one" in out["e6"]


#**************************************#
#   fid-a's csi tools come out whole   #
#**************************************#
@needs_octave
def test_fid_a_csi_tools_come_out_parsable(tmp_path):
    copies = arguments.rewrite(str(externals.path("fid-a")), str(tmp_path))
    assert len(copies) == 33
    names = sorted(os.path.basename(c) for c in copies)
    assert {"getDimension.m", "op_CSIApodize.m", "op_CSItoMRS.m", "op_CSIFourierTransform.m"} <= set(names)

    out = run_octave(f"""
        files = dir(fullfile('{tmp_path}', '*.m')); failed = {{}};
        for k = 1:numel(files)
            try, __parse_file__(fullfile('{tmp_path}', files(k).name));
            catch err, failed{{end + 1}} = files(k).name; end
        end
        out = struct('n', numel(files), 'failed', {{failed}});
    """)
    assert out["n"] == 33 and out["failed"] == []


# FID-A's own phantom for its apodization test (tests/MRSI/processingTools/testop_CSIApodize.m),
# with fewer time points
PHANTOM = """
    M = struct(); M.fov = struct('x', 200, 'y', 200, 'z', 10);
    M.voxelSize = struct('x', 10, 'y', 10, 'z', 10);
    M.coordinates = struct('x', -95:10:95, 'y', -95:10:95, 'z', 0);
    M.data = ones(16, 20, 20); M.dims = struct('t', 1, 'kx', 2, 'ky', 3);
    M.flags = struct('apodized', 0, 'spatialFT', 0);
"""


#*****************************************#
#   fid-a gives in octave what matlab     #
#*****************************************#
@needs_octave
@needs_matlab
def test_fid_a_apodizes_in_octave_as_it_does_in_matlab(tmp_path):
    """FID-A as published in MATLAB against its rewritten copies in Octave, on FID-A's own
    phantom: the name-value option taken, the default taken, and a getter with a class-only
    declaration that Octave 9 cannot parse."""
    fida = externals.path("fid-a")
    arguments.rewrite(str(fida), str(tmp_path))
    body = PHANTOM + """
        cosine = op_CSIApodize(M, "functionType", 'cosine');
        default = op_CSIApodize(M);
        out = struct('cosine', cosine.data(1, :, :), 'default', default.data(1, :, :), ...
                     'flag', cosine.flags.apodized, 'dim', getDimension(M, 'ky'));
    """
    matlab = run_matlab(f"addpath(genpath('{fida}'));\n" + body)
    octave = run_octave(f"addpath(genpath('{fida}')); addpath('{tmp_path}');\n" + body)

    for key in ("cosine", "default"):
        np.testing.assert_allclose(np.asarray(octave[key]), np.asarray(matlab[key]), rtol=1e-12)
    assert octave["flag"] == matlab["flag"] == 1 and octave["dim"] == matlab["dim"] == 3
    assert not np.allclose(np.asarray(octave["cosine"]), np.asarray(octave["default"]))


#*****************************************#
#   without the copies octave fails       #
#*****************************************#
@needs_octave
def test_without_the_copies_octave_cannot_run_them():
    out = run_octave(f"""
        addpath(genpath('{externals.path("fid-a")}'));
        {PHANTOM}
        try, op_CSIApodize(M); msg = ''; catch err, msg = err.message; end
        out = struct('msg', msg);
    """)
    assert "parse error" in out["msg"]


#*****************************************#
#   a session has the copies in front     #
#*****************************************#
@needs_octave
def test_a_session_has_the_copies_ahead_of_the_toolbox():
    from mrsuite import fid_a
    where = str(fid_a.bridge.octave.eval("which('op_CSIApodize')", nout=1))
    assert "mrsuite_arguments_" in where and where.endswith("op_CSIApodize.m")
    assert str(fid_a.bridge.octave.eval("which('op_averaging')", nout=1)).startswith(
        str(externals.path("fid-a")))
