"""Reset one LIBERO env repeatedly, calling the inner robosuite reset directly so errors are not swallowed."""
import os
import time
import traceback

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
init_states = suite.get_task_init_states(0)
env = OffScreenRenderEnv(
    bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
    camera_heights=256,
    camera_widths=256,
)
env.seed(0)
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for i in range(N):
    t0 = time.perf_counter()
    try:
        env.env.reset()  # inner reset: no silent retry loop
        env.set_init_state(init_states[i % len(init_states)])
        print(f"reset {i + 1}: ok ({time.perf_counter() - t0:.2f}s), open files: {len(os.listdir('/proc/self/fd'))}", flush=True)
    except Exception:
        print(f"reset {i + 1}: FAILED", flush=True)
        traceback.print_exc()
        break
