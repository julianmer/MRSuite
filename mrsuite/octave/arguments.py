####################################################################################################
#                                           arguments.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/11/26                                                                                #
#                                                                                                  #
# Purpose: MATLAB `arguments` blocks rewritten into plain code for Octave. Octave parses the       #
#          block at best and never runs it (feature request #59405, open since 2020), so a         #
#          function that relies on it for its defaults, its name-value options or its              #
#          conversions fails or, worse, runs wrong. Each such file of a toolbox gets a copy with   #
#          the block replaced by the equivalent nargin, varargin and validator code, and the copy  #
#          goes on the Octave path ahead of the toolbox, as the shims do; the toolbox's own file   #
#          is never touched.                                                                       #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import atexit
import os
import re
import shutil
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

BLOCK = re.compile(r"^(\s*)arguments\s*(?:\(\s*(\w+)\s*\))?\s*$")
HEADER = re.compile(r"^\s*function\s*(?:(\[[^\]]*\]|[A-Za-z_]\w*)\s*=\s*)?([A-Za-z_]\w*)\s*"
                    r"(?:\((.*)\))?\s*;?\s*$", re.S)
NAME = re.compile(r"\s*([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?")
CLASS = re.compile(r"[A-Za-z_][\w.]*")
IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")
PAIRS = {"(": ")", "[": "]", "{": "}"}
MARK = "% rewritten by MRSuite from a MATLAB arguments block (mrsuite.octave.arguments)"


#**************************************************************************************************#
#                                        Class Unsupported                                         #
#**************************************************************************************************#
#                                                                                                  #
# A block the rewrite does not cover; the file is left as it is.                                   #
#                                                                                                  #
#**************************************************************************************************#
class Unsupported(ValueError):
    """A block the rewrite does not cover; the file is left as it is."""


#**************************************************************************************************#
#                                           Class Entry                                            #
#**************************************************************************************************#
#                                                                                                  #
# One line of an arguments block: ``name[.field] [(size)] [class] [{validators}] [= default]``.    #
#                                                                                                  #
#**************************************************************************************************#
@dataclass
class Entry:
    """One line of an arguments block: ``name[.field] [(size)] [class] [{validators}] [= default]``."""
    name: str
    field: Optional[str]
    size: Optional[List[str]]
    cls: Optional[str]
    validators: List[str]
    default: Optional[str]

    #*******************#
    #   is name value   #
    #*******************#
    @property
    def is_name_value(self) -> bool:
        return self.field is not None

    #***************#
    #   reference   #
    #***************#
    @property
    def reference(self) -> str:
        """The variable the entry stands for, as the body reads it."""
        return f"{self.name}.{self.field}" if self.field else self.name


#**********#
#   code   #
#**********#
def code(line: str) -> str:
    """A line without its comment, aware of quotes and of the transpose ``'``."""
    out, quote, i = [], None, 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == quote:
                if i + 1 < len(line) and line[i + 1] == quote:    # a doubled quote inside
                    out.append(c)
                    i += 1
                else:
                    quote = None
        elif c == "%":
            break
        elif c == '"' or (c == "'" and not (out and (out[-1].isalnum() or out[-1] in ")]}._'"))):
            quote = c
        out.append(c)
        i += 1
    return "".join(out).rstrip()


#*******************#
#   logical lines   #
#*******************#
def _joined(lines: List[str]) -> str:
    """Physical lines as one statement: continuations (``...``) joined, comments dropped."""
    parts = []
    for line in lines:
        text = code(line)
        if text.endswith("..."):
            text = text[:-3]
        parts.append(text.strip())
    return " ".join(parts).strip()


#*************#
#   closing   #
#*************#
def _closing(text: str, start: int) -> int:
    """Index of the bracket closing the one at ``start``."""
    depth, quote, i = 0, None, start
    while i < len(text):
        c = text[i]
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c in PAIRS:
            depth += 1
        elif c in PAIRS.values():
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise Unsupported(f"unbalanced brackets in '{text}'")


#***************#
#   top-level   #
#***************#
def _split(text: str) -> List[str]:
    """``text`` split at the commas outside brackets and quotes."""
    out, depth, quote, start = [], 0, None, 0
    for i, c in enumerate(text):
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c in PAIRS:
            depth += 1
        elif c in PAIRS.values():
            depth -= 1
        elif c == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    out.append(text[start:].strip())
    return [o for o in out if o]


#***********#
#   entry   #
#***********#
def parse_entry(text: str) -> Entry:
    """One declaration of an arguments block, parsed."""
    m = NAME.match(text)
    if not m:
        raise Unsupported(f"not an argument declaration: '{text}'")
    name, field = m.group(1), m.group(2)
    pos = m.end()
    size = cls = default = None
    validators: List[str] = []

    rest = text[pos:].lstrip()
    if rest.startswith("("):
        end = _closing(rest, 0)
        size = [d.strip() for d in rest[1:end].split(",")]
        rest = rest[end + 1:].lstrip()
    m = CLASS.match(rest)
    if m:
        cls = m.group(0)
        rest = rest[m.end():].lstrip()
    if rest.startswith("{"):
        end = _closing(rest, 0)
        validators = _split(rest[1:end])
        rest = rest[end + 1:].lstrip()
    if rest.startswith("="):
        default = rest[1:].strip().rstrip(";").strip()
        rest = ""
    if rest.strip(" ;"):
        raise Unsupported(f"cannot read '{text}'")
    return Entry(name, field, size, cls, validators, default)


#************#
#   header   #
#************#
def parse_header(text: str) -> Tuple[str, str, List[str]]:
    """A function line as (outputs with their ``=``, name, parameters)."""
    m = HEADER.match(text)
    if not m:
        raise Unsupported(f"not a function line: '{text}'")
    outs = f"{m.group(1)} = " if m.group(1) else ""
    params = [p.strip() for p in m.group(3).split(",")] if m.group(3) and m.group(3).strip() else []
    return outs, m.group(2), params


#****************#
#   validation   #
#****************#
def _checks(entry: Entry, indent: str) -> List[str]:
    """The conversions and validators of one entry, on the variable it stands for."""
    ref, out = entry.reference, []
    if entry.cls or entry.size:
        size = "[" + " ".join("NaN" if d == ":" else d for d in entry.size) + "]" \
            if entry.size else "[]"
        out.append(f"{indent}{ref} = mrsuite_cast({ref}, '{entry.cls or ''}', {size}, '{ref}');")
    for v in entry.validators:
        out.append(f"{indent}{v}({ref});" if IDENTIFIER.match(v) else f"{indent}{v};")
    return out


#*************#
#   rewrite   #
#*************#
def rewrite_block(header: str, entries: List[Entry], kind: Optional[str],
                  indent: str) -> Tuple[str, List[str]]:
    """
    One function's header and the code standing in for its arguments block.

    Positional arguments keep their place; from the first optional one on, and for the
    name-value ones, the call's remaining inputs arrive as ``varargin`` and are sorted out
    as MATLAB does: an optional positional is taken unless the input is the name of a
    name-value option, which ends the positional part; the pairs fill the structs the
    block names, case-insensitively, defaults first. Every declared argument then goes
    through its class and size conversion and its validators.

    Args:
        header (str): The function line, continuations joined.
        entries (List[Entry]): The block's declarations.
        kind (Optional[str]): The block's qualifier, ``Input`` or none.
        indent (str): Indentation of the block.

    Returns:
        Tuple[str, List[str]]: The new function line and the lines replacing the block.

    Raises:
        Unsupported: For ``Output`` and ``Repeating`` blocks, a ``varargin`` the block
            does not declare, a required argument after an optional one, or name-value
            structs that are not the function's last parameters.
    """
    if kind not in (None, "Input"):
        raise Unsupported(f"an arguments ({kind}) block")
    outs, name, params = parse_header(header)
    if "varargin" in params:
        raise Unsupported("varargin beside an arguments block")

    structs: List[str] = []
    for e in entries:
        if e.is_name_value and e.name not in structs:
            structs.append(e.name)
    positional = params[:len(params) - len(structs)] if structs else params
    if structs and set(params[len(positional):]) != set(structs):
        raise Unsupported("name-value structs are not the last parameters")

    declared: Dict[str, Entry] = {e.name: e for e in entries if not e.is_name_value}
    required, optional = [], []
    for p in positional:
        e = declared.get(p)
        if e is not None and e.default is not None:
            optional.append(e)
        elif optional:
            raise Unsupported(f"required argument '{p}' after an optional one")
        else:
            required.append(p)

    names = [e.field for e in entries if e.is_name_value]
    lines = [f"{indent}{MARK}"]
    if optional or structs:
        header = f"function {outs}{name}({', '.join(required + ['varargin'])})"
        lines.append(f"{indent}mrsuite_args = varargin; mrsuite_k = 0;")
    if structs:
        cell = "{" + ", ".join(f"'{n}'" for n in names) + "}"
        lines.append(f"{indent}mrsuite_names = {cell};")
    stop = " && ~mrsuite_isname(mrsuite_args{mrsuite_k + 1}, mrsuite_names)" if structs else ""
    for e in required:
        if e in declared:
            lines += _checks(declared[e], indent)
    for e in optional:
        lines += [f"{indent}if mrsuite_k < numel(mrsuite_args){stop}",
                  f"{indent}    mrsuite_k = mrsuite_k + 1; {e.name} = mrsuite_args{{mrsuite_k}};",
                  f"{indent}else",
                  f"{indent}    {e.name} = {e.default};",
                  f"{indent}end"]
        lines += _checks(e, indent)
    if structs:
        lines.append(f"{indent}mrsuite_given = mrsuite_namevalue(mrsuite_args(mrsuite_k + 1:end), "
                     f"mrsuite_names, '{name}');")
        for s in structs:
            lines.append(f"{indent}{s} = struct();")
        for e in entries:
            if not e.is_name_value:
                continue
            if e.default is not None:
                lines.append(f"{indent}{e.reference} = {e.default};")
            lines.append(f"{indent}if isfield(mrsuite_given, '{e.field}'), "
                         f"{e.reference} = mrsuite_given.{e.field}; end")
            checks = _checks(e, indent + "    ")
            if checks:
                lines += [f"{indent}if isfield({e.name}, '{e.field}')", *checks, f"{indent}end"]
    return header, lines


#***************#
#   translate   #
#***************#
def translate(source: str) -> Optional[str]:
    """
    The text of a .m file with every arguments block rewritten; None when it has none.

    Raises:
        Unsupported: When a block cannot be rewritten; the caller leaves the file alone.
    """
    lines = source.splitlines(keepends=True)
    if not any(BLOCK.match(code(line)) for line in lines):
        return None
    out, i = [], 0
    while i < len(lines):
        m = BLOCK.match(code(lines[i]))
        if not m:
            out.append(lines[i])
            i += 1
            continue
        indent, kind = m.group(1), m.group(2)
        # the block's entries, up to its own end
        j, entries, pending = i + 1, [], []
        while j < len(lines) and code(lines[j]).strip() != "end":
            pending.append(lines[j])
            if not code(lines[j]).endswith("..."):
                text = _joined(pending)
                pending = []
                if text:
                    entries.append(parse_entry(text))
            j += 1
        if j == len(lines) or pending:
            raise Unsupported("an arguments block without its end")
        # the function line above, continuations joined, replaced in what is already written
        start = len(out) - 1
        while start >= 0 and not code(out[start]).lstrip().startswith("function"):
            start -= 1
        if start < 0:
            raise Unsupported("an arguments block without a function line")
        stop = start
        while code(out[stop]).endswith("..."):
            stop += 1
        header, body = rewrite_block(_joined(out[start:stop + 1]), entries, kind, indent)
        newline = lines[i][len(lines[i].rstrip("\r\n")):] or "\n"
        out[start:stop + 1] = [re.match(r"\s*", out[start]).group(0) + header + newline]
        out += [line + newline for line in body]
        i = j + 1
    return "".join(out)


#*************#
#   skipped   #
#*************#
def _skipped(path: str) -> bool:
    """Folders a flat copy cannot stand in for: a class's, a package's, a private one, a
    hidden one."""
    return any(part.startswith(("@", "+", ".")) or part == "private"
               for part in path.split(os.sep) if part not in ("", "."))


#*************#
#   rewrite   #
#*************#
def rewrite(root: str, into: str) -> List[str]:
    """
    Copies of ``root``'s .m files that hold arguments blocks, rewritten, in ``into``.

    Files in class and private folders are left out, since a copy elsewhere would not be
    found as they are; so is a file whose block the rewrite does not cover. Both are
    reported in one warning, and such a function then fails under Octave as it would
    have anyway.

    Args:
        root (str): A toolbox checkout.
        into (str): The folder the copies go to, made when the first one is written.

    Returns:
        List[str]: The copies written.
    """
    written, left = [], []
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            if not name.endswith(".m"):
                continue
            path = os.path.join(folder, name)
            with open(path, encoding="utf-8", errors="replace") as fh:
                source = fh.read()
            if "arguments" not in source:
                continue
            try:
                text = translate(source)
            except Unsupported as exc:
                left.append(f"{os.path.relpath(path, root)} ({exc})")
                continue
            if text is None:
                continue
            if _skipped(os.path.relpath(folder, root)):
                left.append(f"{os.path.relpath(path, root)} (in a class or private folder)")
                continue
            os.makedirs(into, exist_ok=True)
            with open(os.path.join(into, name), "w", encoding="utf-8") as fh:
                fh.write(text)
            written.append(os.path.join(into, name))
    if left:
        warnings.warn(f"{len(left)} file(s) with MATLAB arguments blocks stay as they are under "
                      f"Octave: {', '.join(left)}", stacklevel=2)
    return written


#***************#
#   rewritten   #
#***************#
@lru_cache(maxsize=None)
def rewritten(root: str) -> Optional[str]:
    """The folder of rewritten copies for a toolbox, made once per process; None when the
    toolbox has no arguments blocks."""
    from mrsuite.octave import scratch
    into = scratch("mrsuite_arguments_")
    atexit.register(shutil.rmtree, into, True)
    if rewrite(root, into):
        return into
    shutil.rmtree(into, True)
    return None
