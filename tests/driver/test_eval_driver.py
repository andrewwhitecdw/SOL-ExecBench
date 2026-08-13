import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_monkey_patch_check_receives_integrity_snapshot(tmp_path):
    '''Regression: check_monkey_patch must receive the integrity snapshot and globals.

    Previously the driver called check_monkey_patch with no arguments, while the
    function's contract requires (integrity_snapshot, globals_namespace). This
    test executes the generated driver in a subprocess with all real compute
    short-circuited, and verifies that check_monkey_patch is invoked with the
    same snapshot and namespace used by the other integrity checks.
    '''
    staging = tmp_path / 'staging'
    staging.mkdir()

    definition = {
        'name': 'test-monkey-patch-args',
        'outputs': {},
        'inputs': {},
        'reference': 'def run(x):\n    return x\n',
        'axes': {},
    }
    (staging / 'definition.json').write_text(json.dumps(definition))

    solution = {
        'name': 'test-solution',
        'spec': {
            'entry_point': 'solution::run',
            'languages': ['python'],
            'destination_passing_style': False,
        },
    }
    (staging / 'solution.json').write_text(json.dumps(solution))

    (staging / 'solution.py').write_text('def run(x):\n    return x\n')

    workload = {'name': 'w1', 'axes': {}, 'inputs': {}, 'tolerance': {}}
    (staging / 'workload.jsonl').write_text(json.dumps(workload) + '\n')

    config = {
        'warmup_runs': 1,
        'iterations': 1,
        'seed': 0,
        'benchmark_reference': False,
        'lock_clocks': False,
    }
    (staging / 'config.json').write_text(json.dumps(config))

    driver_template = (
        Path(__file__).parents[2]
        / 'src'
        / 'sol_execbench'
        / 'driver'
        / 'templates'
        / 'eval_driver.py'
    )
    (staging / 'eval_driver.py').write_text(driver_template.read_text())

    harness = staging / '_test_harness.py'
    harness.write_text(
        f'''
import os
import importlib.util
import sys

import torch

from sol_execbench.core import Correctness
from sol_execbench.core.bench.reward_hack import RewardHackDetected
import sol_execbench.core.bench.reward_hack as rh
import sol_execbench.core.bench.correctness as corr
import sol_execbench.core.bench.io as io
import sol_execbench.core.bench.timing as timing
import sol_execbench.core.bench.clock_lock as clk

# Save the real stdout fd before the driver redirects it.
_real_stdout_fd = os.dup(1)
_real_stdout = os.fdopen(_real_stdout_fd, 'w', buffering=1)

captured = {{}}

def fake_check_monkey_patch(snapshot, namespace):
    captured['snapshot_id'] = id(snapshot)
    captured['namespace_id'] = id(namespace)
    raise RewardHackDetected('monkey-patch check invoked')

rh.check_monkey_patch = fake_check_monkey_patch
rh.check_eval_integrity = lambda snap, ns: None
rh.check_lazy_outputs = lambda outputs: None
