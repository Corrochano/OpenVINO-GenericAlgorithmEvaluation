"""
Copyright 2026 Álvaro Corrochano López

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import argparse

import numpy as np
import openvino as ov


def main(device):
    print("[INFO] Warming up...")

    device_names = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU", "all": "AUTO"}
    device_name = device_names.get(device.lower())
    if device_name is None:
        raise ValueError("device must be one of: cpu, gpu, npu, all")

    core = ov.Core()
    compiled_model = core.compile_model(
        "nbody1024_model_fp16.xml",
        device_name=device_name,
    )

    n_bodies = 1024
    pos = np.random.randn(n_bodies, 3).astype(np.float16)
    vel = np.zeros((n_bodies, 3), dtype=np.float16)
    mass = np.ones((n_bodies, 1), dtype=np.float16)
    dt = np.array([0.01], dtype=np.float16)

    for _ in range(100):
        outputs = compiled_model([pos, vel, mass, dt])
        pos = outputs[0]
        vel = outputs[1]

    print("+++ Warmup Done +++")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="python warmup.py device")
    parser.add_argument("device", type=str, help="device: cpu/gpu/npu/all")
    args = parser.parse_args()
    main(args.device)
