#!/usr/bin/env python3
"""Diagnostic relink: one changed libEnzyme source against a finished compile tree, output in scratch.

usage: python3 -I relink.py [-j N] [--as COMMIT] TREE SRC OUT [FILE...]

  TREE  a libEnzyme compile tree that build.sh left, <root>/build/<commit>-lib<M>
        (<root> is the build root D, D/full-debug or a lane's KB_DOGFOOD_ROOT). Only read.
  SRC   the modified native source: a checkout of the native repository, or its enzyme/ directory.
  OUT   output root. Refused inside the shared build root D, inside TREE's <root>, or inside SRC.
        OUT/<commit>/llvm<M>/  libEnzyme-<M>.so (relinked), libEnzymeBCLoad-<M>.so (TREE's, unchanged),
                               SHA256SUMS, RELINK_INFO
        OUT/obj/llvm<M>/       the recompiled objects and their compiler logs
        KB_LIBENZYME_DOGFOOD_ROOT=OUT then loads the relinked build in place of <commit>.
  FILE  changed files, relative to enzyme/ (Enzyme/GradientUtils.cpp) or to SRC's checkout. A .cpp
        recompiles its own object; a header recompiles every libEnzyme-<M> object whose dependency
        file names it. With no FILE, SRC must be a git checkout that has <commit>: the files that
        differ from it (tracked and untracked) are the list.
  -j N         compile N objects at once (default 1).
  --as COMMIT  install under OUT/COMMIT instead of OUT/<commit>, for an Enzyme.jl checkout that
               declares COMMIT.

Each libEnzyme-<M> object is selected by its exact output path, TREE/Enzyme/CMakeFiles/Enzyme-<M>.dir/
<file>.o, and exactly one compile_commands.json entry must produce it: the LLVMEnzyme-<M>, ClangEnzyme-<M>
and LLDEnzyme-<M> plugins compile the same sources with other flags. Every output goes to OUT; the compiler
and linker run where the build ran them, so the flags read TREE's generated headers as the build did.

Before compiling, the tree's unchanged objects are linked once into OUT and compared with the installed
<root>/<commit>/llvm<M>/SHA256SUMS: a tree whose objects no longer reproduce the published library (a stray
object, a rebuild in place) is refused. Without that manifest the check is reported as not run.

Refused (exit 2) rather than relinked: a change to a build input the relink cannot regenerate (a TableGen
.td file, CMake files, tools/), a change that only libEnzymeBCLoad-<M> compiles, a file no libEnzyme-<M>
object depends on when named explicitly, a SRC that differs from <commit> in a libEnzyme file FILE leaves
out, and a tree whose link line and compile commands disagree. For those, build a lane-private tree:
KB_DOGFOOD_ROOT=<dir> KB_DOGFOOD_SRC=<checkout> build.sh lib<M>.

Use the result for diagnosis and sweeps only, never as a published build.
Exit status: 0 after RELINK_OK; 1 after RELINK_FAIL (compile, link or tree check); 2 for a refusal.
"""
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys

TREE_NAME = re.compile(r'^([0-9a-f]{40})-lib([0-9]+)$')
COMMIT = re.compile(r'^[0-9a-f]{40}$')


class Refusal(Exception):
    pass


class Failure(Exception):
    pass


def refuse(why):
    raise Refusal(why)


def inside(path, root):
    """`path` is `root` or below it, both already resolved."""
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_manifest(path):
    sums = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                sums[parts[1].lstrip('*')] = parts[0]
    return sums


def cache_value(tree, key):
    with open(os.path.join(tree, 'CMakeCache.txt')) as f:
        for line in f:
            name, sep, value = line.rstrip('\n').partition('=')
            if sep and name.split(':')[0] == key:
                return value
    return None


def dep_paths(path):
    """The prerequisites a compiler dependency file (-MD) lists, normalized."""
    with open(path) as f:
        text = f.read().replace('\\\n', ' ')
    deps = []
    for token in re.findall(r'(?:\\.|[^\s\\])+', text):
        if token.endswith(':'):  # the target, or a phony target
            continue
        deps.append(os.path.normpath(token.replace('\\ ', ' ').replace('$$', '$')))
    return deps


def git(top, *args):
    return subprocess.run(['git', '-C', top, *args], capture_output=True, text=True)


def parse_args(argv):
    jobs, as_commit, rest = 1, None, []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('-h', '--help'):
            print(__doc__)
            sys.exit(0)
        elif a == '-j' and i + 1 < len(argv):
            jobs = argv[i + 1]
            i += 1
        elif a.startswith('-j') and len(a) > 2:
            jobs = a[2:]
        elif a == '--as' and i + 1 < len(argv):
            as_commit = argv[i + 1]
            i += 1
        elif a.startswith('--as='):
            as_commit = a[5:]
        elif a.startswith('-') and a != '-':
            refuse(f'unknown option {a} (see --help)')
        else:
            rest.append(a)
        i += 1
    if len(rest) < 3:
        refuse('usage: relink.py [-j N] [--as COMMIT] TREE SRC OUT [FILE...] (see --help)')
    if not str(jobs).isdigit() or int(jobs) < 1:
        refuse(f'-j needs a positive integer, not {jobs}')
    if as_commit is not None and not COMMIT.match(as_commit):
        refuse(f'--as needs a full 40-character commit, not {as_commit}')
    return int(jobs), as_commit, rest[0], rest[1], rest[2], rest[3:]


class Tree:
    """A finished build.sh compile tree for libEnzyme-<M>, read only."""

    def __init__(self, path):
        self.path = os.path.realpath(path)
        m = TREE_NAME.match(os.path.basename(self.path))
        if not os.path.isdir(self.path) or not m:
            refuse(f'{path} is not a libEnzyme compile tree <root>/build/<commit>-lib<M>')
        self.commit, self.M = m.group(1), m.group(2)
        self.root = os.path.dirname(os.path.dirname(self.path))
        self.enzyme = os.path.join(self.path, 'Enzyme')
        self.objdir = os.path.join(self.enzyme, 'CMakeFiles', f'Enzyme-{self.M}.dir')
        self.link_txt = os.path.join(self.objdir, 'link.txt')
        self.bcload = os.path.join(self.path, 'BCLoad', f'libEnzymeBCLoad-{self.M}.so')
        for need in (os.path.join(self.path, 'compile_commands.json'), os.path.join(self.path, 'CMakeCache.txt'),
                     self.link_txt, self.bcload):
            if not os.path.isfile(need):
                refuse(f'{path} has no {os.path.relpath(need, self.path)}; is its lib{self.M} build finished?')
        source = cache_value(self.path, 'CMAKE_HOME_DIRECTORY')
        if not source:
            refuse(f'{path}/CMakeCache.txt names no CMAKE_HOME_DIRECTORY')
        self.source = os.path.normpath(source)  # the enzyme/ directory the tree was built from
        self.load_commands()
        self.load_link()

    def load_commands(self):
        with open(os.path.join(self.path, 'compile_commands.json')) as f:
            entries = json.load(f)
        self.objects = {}  # object (absolute) -> compile entry, libEnzyme-<M> only
        self.by_source = {}  # source relative to enzyme/ -> object, libEnzyme-<M> only
        self.other_targets = {}  # source relative to enzyme/ -> other targets that compile it
        prefix = self.objdir + os.sep
        for e in entries:
            argv = shlex.split(e['command'])
            out = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == '-o']
            src = os.path.normpath(os.path.join(e['directory'], e['file']))
            rel = os.path.relpath(src, self.source)
            obj = os.path.normpath(os.path.join(e['directory'], out[0])) if len(out) == 1 else None
            if obj is None or not obj.startswith(prefix):
                target = (obj or e.get('output', '?')).split(os.sep + 'CMakeFiles' + os.sep)[-1].split(os.sep)[0]
                self.other_targets.setdefault(rel, set()).add(target)
                continue
            if rel.startswith('..'):
                refuse(f'compile_commands.json builds {obj} from {src}, outside the tree source {self.source}')
            expected = os.path.join(self.objdir, os.path.relpath(src, os.path.join(self.source, 'Enzyme')) + '.o')
            if obj != expected:
                refuse(f'compile_commands.json writes {src} to {obj}, not {expected}')
            if obj in self.objects or rel in self.by_source:
                refuse(f'compile_commands.json has more than one entry for {obj}')
            self.objects[obj] = dict(e, argv=argv, rel=rel)
            self.by_source[rel] = obj
        if not self.objects:
            refuse(f'compile_commands.json has no Enzyme-{self.M} object')

    def load_link(self):
        with open(self.link_txt) as f:
            lines = [line for line in f.read().splitlines() if line.strip()]
        if len(lines) != 1:
            refuse(f'{self.link_txt} has {len(lines)} command lines, expected 1')
        self.link_argv = shlex.split(lines[0])
        linked = [os.path.normpath(os.path.join(self.enzyme, a)) for a in self.link_argv if a.endswith('.o')]
        if sorted(linked) != sorted(self.objects) or len(set(linked)) != len(linked):
            refuse(f'{self.link_txt} links {len(linked)} objects, which are not exactly the '
                   f'{len(self.objects)} Enzyme-{self.M} objects of compile_commands.json')
        if self.link_argv.count('-o') != 1:
            refuse(f'{self.link_txt} does not name exactly one -o')

    def dependents(self):
        """source relative to enzyme/ -> the libEnzyme-<M> objects whose dependency file names it."""
        deps, missing = {}, []
        for obj in self.objects:
            d = obj + '.d'
            if not os.path.isfile(d):
                missing.append(d)
                continue
            for p in dep_paths(d):
                if os.path.isabs(p) and inside(p, self.source):
                    deps.setdefault(os.path.relpath(p, self.source), set()).add(obj)
        return deps, missing

    def link(self, output, replace=None):
        """The link line with its output in `output`, each object in `replace` swapped, no dependency file."""
        replace = dict(replace or {})
        argv, used = [], set()
        it = iter(range(len(self.link_argv)))
        for i in it:
            a = self.link_argv[i]
            if a == '-o':
                argv += ['-o', output]
                next(it)
            elif a.startswith('-Wl,--dependency-file='):
                continue
            elif a.endswith('.o'):
                obj = os.path.normpath(os.path.join(self.enzyme, a))
                if obj in replace:
                    argv.append(replace[obj])
                    used.add(obj)
                else:
                    argv.append(obj)
            else:
                argv.append(a)
        if used != set(replace):
            refuse(f'the link line does not name {sorted(set(replace) - used)}')
        return argv


def build_input(rel):
    """A file the build turns into libEnzyme only through a step a relink does not rerun."""
    parts = rel.split('/')
    cmake = parts[-1] == 'CMakeLists.txt' or rel.endswith('.cmake')
    return rel.endswith('.td') or parts[0] == 'tools' or (cmake and parts[0] != 'test')


def classify(tree, files, deps, missing_deps, explicit):
    """The objects to recompile, and the listed files that do not affect libEnzyme-<M>."""
    recompile, ignored = set(), []
    for rel in files:
        objs = set(deps.get(rel, ()))
        if rel in tree.by_source:
            objs.add(tree.by_source[rel])
        if not rel.endswith('.cpp') and not objs and missing_deps:
            refuse(f'{len(missing_deps)} dependency files are missing (first: {missing_deps[0]}), '
                   f'so the objects that include {rel} are unknown')
        if objs:
            recompile |= objs
            continue
        if build_input(rel):
            refuse(f'{rel} is a build input a relink cannot regenerate; build a lane-private tree '
                   f'(KB_DOGFOOD_ROOT=<dir> KB_DOGFOOD_SRC=<checkout> build.sh lib{tree.M})')
        targets = tree.other_targets.get(rel, set())
        if f'EnzymeBCLoad-{tree.M}.dir' in targets:
            refuse(f'{rel} is compiled into libEnzymeBCLoad-{tree.M}, which a relink copies unchanged; '
                   f'build a lane-private tree')
        if explicit:
            refuse(f'no libEnzyme-{tree.M} object depends on {rel}: is the path relative to enzyme/, '
                   f'and is this the right tree?')
        ignored.append(rel)
    return recompile, ignored


def main(argv):
    jobs, as_commit, tree_arg, src_arg, out_arg, file_args = parse_args(argv)
    tree = Tree(tree_arg)
    commit = as_commit or tree.commit

    src = os.path.realpath(src_arg)
    if os.path.isdir(os.path.join(src, 'enzyme', 'Enzyme')):
        enzyme = os.path.join(src, 'enzyme')
    elif os.path.isdir(os.path.join(src, 'Enzyme')) and os.path.isfile(os.path.join(src, 'CMakeLists.txt')):
        enzyme = src
    else:
        refuse(f'{src_arg} is neither a native Enzyme checkout (with enzyme/) nor its enzyme/ directory')

    out = os.path.realpath(out_arg)
    published = os.path.realpath(os.path.expanduser('~/.local/state/kb-agents/libenzyme-dogfood'))
    for root, what in ((published, 'the shared build root'), (tree.root, "the tree's build root"),
                       (src, 'the source checkout')):
        if inside(out, root):
            refuse(f'{out_arg} resolves to {out}, inside {what} {root}; choose a scratch directory')

    # Normalize FILE arguments to paths relative to enzyme/.
    top_run = git(enzyme, 'rev-parse', '--show-toplevel')
    top = os.path.realpath(top_run.stdout.strip()) if top_run.returncode == 0 else None
    files = []
    for f in file_args:
        p = os.path.realpath(f if os.path.isabs(f) else os.path.join(enzyme, f))
        if not os.path.isabs(f) and not os.path.exists(p) and f.startswith('enzyme/'):
            p = os.path.realpath(os.path.join(os.path.dirname(enzyme), f))
        if not inside(p, enzyme) or not os.path.isfile(p):
            refuse(f'{f} is not a file under {enzyme}')
        rel = os.path.relpath(p, enzyme)
        if rel not in files:
            files.append(rel)

    # What differs from the tree's commit, where SRC can say.
    differing, provenance = None, None
    if top and git(top, 'rev-parse', '--verify', '-q', f'{tree.commit}^{{commit}}').returncode == 0:
        prefix = os.path.relpath(enzyme, top)
        changed = git(top, 'diff', '--name-only', '--no-renames', tree.commit, '--', prefix)
        untracked = git(top, 'ls-files', '--others', '--exclude-standard', '--', prefix)
        if changed.returncode or untracked.returncode:
            refuse(f'git could not compare {top} with {tree.commit}: {changed.stderr}{untracked.stderr}')
        differing = sorted({os.path.relpath(os.path.join(top, line), enzyme)
                            for line in (changed.stdout + untracked.stdout).splitlines() if line})
        head = git(top, 'rev-parse', 'HEAD').stdout.strip()
        provenance = f'{top} at {head}, compared with {tree.commit}: {len(differing)} files differ under enzyme/'
    deps, missing_deps = tree.dependents()
    if differing is None:
        if not files:
            refuse(f'{src_arg} is not a git checkout that has {tree.commit}; name the changed files')
        provenance = (f'unverified: {src_arg} is not a git checkout that has {tree.commit}, '
                      f'so only the named files are taken as changed')
        print(f'warning: {provenance}')
    elif files:
        present = [rel for rel in differing if os.path.exists(os.path.join(enzyme, rel))]
        unlisted = [rel for rel in present if rel not in files and
                    (rel in tree.by_source or rel in deps or build_input(rel))]
        if unlisted:
            refuse(f'{src_arg} also differs from {tree.commit} in {", ".join(unlisted)}, which libEnzyme-{tree.M} '
                   f'depends on; name them too, or revert them')
    gone = [rel for rel in (differing or []) if not os.path.exists(os.path.join(enzyme, rel))]
    gone_used = [rel for rel in gone if rel in tree.by_source or rel in deps]
    if gone_used:
        refuse(f'{", ".join(gone_used)} no longer exist in {src_arg}; a deleted source needs a full build')
    explicit = bool(files)
    if not explicit:
        files = [rel for rel in differing if rel not in gone]
        if not files:
            refuse(f'{src_arg} does not differ from {tree.commit} under enzyme/; nothing to relink')
    recompile, ignored = classify(tree, files, deps, missing_deps, explicit)
    for rel in ignored:
        print(f'ignored, not part of libEnzyme-{tree.M}: {rel}')
    if not recompile:
        refuse('nothing to recompile')

    objout = os.path.join(out, 'obj', f'llvm{tree.M}')
    leaf = os.path.join(out, commit, f'llvm{tree.M}')
    os.makedirs(objout, exist_ok=True)

    # 1. The tree's unchanged objects must still give the installed library.
    manifest = os.path.join(tree.root, tree.commit, f'llvm{tree.M}', 'SHA256SUMS')
    lib, bc = f'libEnzyme-{tree.M}.so', f'libEnzymeBCLoad-{tree.M}.so'
    sums = read_manifest(manifest) if os.path.isfile(manifest) else {}
    if lib in sums and bc in sums:
        check = os.path.join(objout, f'tree-check-{lib}')
        r = subprocess.run(tree.link(check), cwd=tree.enzyme, capture_output=True, text=True)
        got = sha256(check) if r.returncode == 0 else None
        if os.path.exists(check):
            os.remove(check)
        if r.returncode:
            raise Failure(f'linking the tree unchanged failed:\n{r.stdout}{r.stderr}')
        if got != sums[lib] or sha256(tree.bcload) != sums[bc]:
            raise Failure(f'the tree no longer reproduces {manifest}: its objects give {lib} {got}, the manifest '
                          f'says {sums[lib]}; its {bc} is {sha256(tree.bcload)}, the manifest says {sums[bc]}. '
                          f'Rebuild the tree (build.sh lib{tree.M}) or use a lane-private one')
        tree_check = f'the unchanged objects reproduce {manifest} ({lib} {got[:12]})'
    else:
        tree_check = f'not run: no {lib} and {bc} in {manifest}'
    print(f'tree check: {tree_check}')

    # 2. Recompile, each object with its own command, its output and source moved.
    new = {}
    commands = []
    for obj in sorted(recompile):
        e = tree.objects[obj]
        rel_obj = os.path.relpath(obj, tree.objdir)
        target = os.path.join(objout, rel_obj)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        argv, skip = [], False
        for i, a in enumerate(e['argv']):
            if skip:
                skip = False
            elif a in ('-MF', '-MT', '-MQ'):
                skip = True
            elif a in ('-MD', '-MMD'):
                continue
            elif i > 0 and e['argv'][i - 1] == '-o':
                argv.append(target)
            elif i > 0 and e['argv'][i - 1] == '-c':
                argv.append(os.path.join(enzyme, e['rel']))
            else:
                argv.append(a)
        if e['argv'].count('-c') != 1:
            refuse(f'the compile command for {obj} does not name exactly one -c')
        new[obj] = target
        commands.append((obj, target, argv, e['directory']))
    print(f'recompiling {len(commands)} of {len(tree.objects)} objects with -j {jobs}: '
          + ', '.join(os.path.relpath(o, tree.objdir) for o, *_ in commands))

    def compile_one(item):
        obj, target, argv, cwd = item
        if os.path.exists(target):
            os.remove(target)
        with open(target + '.log', 'w') as log:
            r = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        return obj, target, r.returncode

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for obj, target, rc in pool.map(compile_one, commands):
            if rc:
                failed.append(target)
                with open(target + '.log') as log:
                    print(f'compile FAILED {os.path.relpath(obj, tree.objdir)} (exit {rc}), log {target}.log:')
                    print(''.join(log.readlines()[-40:]), end='')
    if failed:
        raise Failure(f'{len(failed)} compiles failed')

    # 3. Relink into scratch and install beside the unchanged BCLoad library.
    built = os.path.join(objout, lib)
    r = subprocess.run(tree.link(built, new), cwd=tree.enzyme, capture_output=True, text=True)
    if r.returncode:
        raise Failure(f'link failed:\n{r.stdout}{r.stderr}')
    os.makedirs(leaf, exist_ok=True)
    for source, name in ((built, lib), (tree.bcload, bc)):
        tmp = os.path.join(leaf, f'.{name}.tmp')
        shutil.copyfile(source, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, os.path.join(leaf, name))  # a process with the old file mapped keeps it
    hashes = {name: sha256(os.path.join(leaf, name)) for name in (lib, bc)}
    with open(os.path.join(leaf, '.SHA256SUMS.tmp'), 'w') as f:
        f.write(''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)))
    os.replace(os.path.join(leaf, '.SHA256SUMS.tmp'), os.path.join(leaf, 'SHA256SUMS'))
    info = [
        f'relink of tree {tree.path}',
        f'tree commit: {tree.commit}',
        f'installed as: {commit}',
        f'host: {os.environ.get("KB_HOST") or socket.gethostname()}',
        f'date: {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}',
        f'tool: {os.path.realpath(__file__)} sha256 {sha256(os.path.realpath(__file__))}',
        f'source: {provenance}',
        f'tree check: {tree_check}',
        'changed files (sha256, path relative to enzyme/):',
        *(f'  {sha256(os.path.join(enzyme, rel))}  {rel}' for rel in sorted(files) if rel not in ignored),
        *(f'  ignored, not part of libEnzyme-{tree.M}: {rel}' for rel in ignored),
        'recompiled objects:',
        *(f'  {os.path.relpath(o, tree.objdir)}' for o in sorted(new)),
        f'{bc}: copied unchanged from the tree',
    ]
    with open(os.path.join(leaf, 'RELINK_INFO'), 'w') as f:
        f.write('\n'.join(info) + '\n')
    print(''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)), end='')
    print(f'installed {leaf}: KB_LIBENZYME_DOGFOOD_ROOT={out} loads it for a declaration of {commit}')
    print('RELINK_OK')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Refusal as e:
        print(f'refusing: {e}')
        sys.exit(2)
    except Failure as e:
        print(str(e))
        print('RELINK_FAIL')
        sys.exit(1)
