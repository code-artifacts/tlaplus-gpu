#!/usr/bin/env python3
"""Device-free product provenance, JNI linkage and device-code comparison.

Loading JNI and comparing SASS never validate a GPU launch, occupancy, races,
capacity or performance. Those gates remain explicitly NOT_VALIDATED.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

REPO = Path(__file__).resolve().parents[2]
ACCEPTED = Path('/data/tmp/nano-recursion-20261115/candidate-compaction-abort')
JDK = Path('/usr/local/jdk/jdk-12/bin')
CUOBJDUMP = '/usr/local/cuda-12.4/bin/cuobjdump'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def functions(path):
    result, name = {}, None
    for line in path.read_text(errors='strict').splitlines():
        match = re.search(r'Function\s*:\s*(\S+)', line)
        if match:
            name = match.group(1)
            if name in result:
                raise ValueError('duplicate device function: ' + name)
            result[name] = []
        elif name:
            # Binary instruction/control words, excluding line-info and source
            # paths. Code addresses are not used as evidence of equality.
            result[name].extend(re.findall(r'/\*\s+0x([0-9a-fA-F]+)\s+\*/', line))
    if not result or not any(result.values()):
        raise ValueError('no device instructions parsed')
    return {k: hashlib.sha256(''.join(v).encode()).hexdigest() for k, v in result.items()}


def resource_comparison(output):
    def normalized(path):
        return '\n'.join(line for line in path.read_text().splitlines()
                         if not line.startswith('identifier = '))
    base = normalized(output / 'accepted-resources.txt')
    result = dict(ignored_lines='only source-path identifier = ... metadata; all resource fields compared',
                  products={name: normalized(output / (name + '-resources.txt')) == base
                            for name in ['observer', 'launch-experiment']})
    destination = output / 'resource-comparison.json'
    with destination.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    assert all(result['products'].values()), 'actual device resource difference; inspect raw dumps'
    return result


def audit(root, output):
    output.mkdir(parents=True, exist_ok=False)
    commands = []
    def execute(cmd, path, env=None):
        with path.open('w') as log:
            rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        commands.append(dict(argv=cmd, cwd=str(REPO), exit_code=rc, log=str(path)))
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        if rc:
            raise RuntimeError('audit command failed; see ' + str(path))

    classes = output / 'classes'
    classes.mkdir()
    execute([str(JDK / 'javac'), '--release', '11', '-cp', str(ACCEPTED / 'current.jar'),
             '-d', str(classes), str(REPO / 'tools/gpu_profile/NativeLoadProbe.java')], output / 'probe-compile.log')
    variants = [('accepted', ACCEPTED), ('observer', root / 'observer'),
                ('launch-experiment', root / 'launch-experiment')]
    artifacts, code, resources, jars = {}, {}, {}, {}
    for name, product in variants:
        jar = product / 'current.jar'
        native = product / 'native/libtlc_gpu_checked_semantic.so'
        assert native.is_file() and jar.is_file(), 'build incomplete: ' + name
        if name != 'accepted':
            manifest = json.loads((product / 'manifest.json').read_text())
            assert manifest['exit_code'] == 0
            for p, expected in manifest['artifacts'].items():
                assert sha(Path(p)) == expected, 'build artifact mismatch'
            for rel, expected in manifest['source'].items():
                assert sha(product / 'source' / rel) == expected, 'build source mismatch'
        artifacts[name] = {str(p): sha(p) for p in [jar, native]}
        with zipfile.ZipFile(jar) as z:
            jars[name] = {i.filename: hashlib.sha256(z.read(i.filename)).hexdigest() for i in z.infolist()}
        env = {k: v for k, v in os.environ.items() if not k.startswith('TLC_GPU_')
               and k not in ['JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH']}
        env.update(LC_ALL='C', LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(product / 'native'))
        execute([str(JDK / 'java'), '-Djava.library.path=' + str(product / 'native'),
                 '-cp', str(classes) + ':' + str(jar), 'tlc2.tool.gpu.NativeLoadProbe'],
                output / (name + '-jni.log'), env)
        commands[-1]['env_override'] = dict(LC_ALL='C', LD_LIBRARY_PATH=env['LD_LIBRARY_PATH'])
        sass = output / (name + '-sass.txt')
        resource = output / (name + '-resources.txt')
        execute([CUOBJDUMP, '--dump-sass', str(native)], sass)
        execute([CUOBJDUMP, '--dump-resource-usage', str(native)], resource)
        code[name] = functions(sass)
        resources[name] = resource.read_text()
    differences = {}
    for name, _ in variants[1:]:
        changed_classes = sorted(k for k in jars[name].keys() | jars['accepted'].keys()
                                 if jars[name].get(k) != jars['accepted'].get(k))
        # javac may emit unchanged nested classes; list actual byte differences,
        # requiring every changed entry to belong to the one observed source.
        assert all(k.startswith('tlc2/tool/gpu/GpuTlaCheckedFrontier') and k.endswith('.class')
                   for k in changed_classes) if name == 'observer' else not changed_classes
        changes = sorted(k for k in code[name].keys() | code['accepted'].keys()
                         if code[name].get(k) != code['accepted'].get(k))
        differences[name] = dict(changed_jar_entries=changed_classes,
                                 device_function_count=len(code[name]), changed_device_functions=changes,
                                 resource_dump_identical=resources[name] == resources['accepted'])
    result = dict(scope='DEVICE_FREE_PROVENANCE_AND_LINKAGE_NOT_GPU_VALIDATION',
                  artifacts=artifacts, differences=differences,
                  device_function_instruction_sha256=code,
                  validation_limits=['SASS equality does not validate launch ownership or execution',
                     'JNI load does not validate CUDA device access',
                     'observer runtime overhead, correctness and performance NOT_VALIDATED'])
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compare-existing-resources', action='store_true')
    a = p.parse_args()
    if a.compare_existing_resources:
        print(json.dumps(resource_comparison(a.output.resolve()), indent=2))
    else:
        assert a.root
        result = audit(a.root.resolve(), a.output.resolve())
        print(json.dumps(result['differences'], indent=2))
