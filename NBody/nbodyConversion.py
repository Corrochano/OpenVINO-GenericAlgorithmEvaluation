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

import openvino as ov
import torch
from torch import nn


class NBodyStep(nn.Module):
    def __init__(
        self,
        G=1.0,
        eps=1e-3,
        dist_floor=0.05,
        w_scale=512.0,
        range_target=64.0,
    ):
        super().__init__()
        self.G = G
        self.eps = eps
        self.dist_floor = dist_floor
        self.w_scale = w_scale
        self.range_target = range_target
        self.dist2_gain = w_scale ** (2.0 / 3.0)
        self.dist2_min = (w_scale ** (2.0 / 3.0)) * (dist_floor ** 2)

    def forward(self, pos, vel, mass, dt):
        pos_c = pos - pos.mean(dim=0, keepdim=True)
        vel_c = vel - vel.mean(dim=0, keepdim=True)
        s = pos_c.abs().amax() / self.range_target
        s = torch.where(s < 1e-3, torch.full_like(s, 1e-3), s)
        ps = pos_c / s
        vs = vel_c / s

        pos_sq_h = 0.5 * torch.sum(ps ** 2, dim=1, keepdim=True)
        dot = torch.matmul(ps, ps.T)
        dist2_s = 2.0 * (pos_sq_h + pos_sq_h.T - dot) + (self.eps / s) ** 2
        dist2_g = dist2_s * (s * s * self.dist2_gain)
        dist2_g = torch.where(
            dist2_g < self.dist2_min,
            torch.full_like(dist2_g, self.dist2_min),
            dist2_g,
        )

        n = pos.shape[0]
        eye = torch.eye(n, dtype=pos.dtype, device=pos.device)
        W = (dist2_g ** (-1.5)) * (1.0 - eye) * mass.view(1, -1)

        sum_W = torch.sum(W, dim=1, keepdim=True)
        M = W - eye * sum_W
        acc_s = torch.matmul(M, ps)

        new_vs = vs + (self.G * self.w_scale * dt) * acc_s
        new_ps = ps + new_vs * dt
        return new_ps * s, new_vs * s


def main(n_bodies, datatype):
    if datatype == "fp32":
        torch_dtype = torch.float32
        compress_fp16 = False
    elif datatype == "fp16":
        torch_dtype = torch.float16
        compress_fp16 = True
    else:
        print("Error: datatype not available! Use 'fp32' or 'fp16'.")
        return

    print("Starting the test for N-Body with OpenVINO and PyTorch...")
    model = NBodyStep().to(dtype=torch_dtype).eval()

    generator = torch.Generator().manual_seed(42)
    pos = torch.randn(n_bodies, 3, generator=generator, dtype=torch_dtype)
    vel = torch.zeros(n_bodies, 3, dtype=torch_dtype)
    mass = torch.ones(n_bodies, 1, dtype=torch_dtype)
    dt = torch.tensor([0.01], dtype=torch_dtype)

    print("--------------------------")
    print("Testing the PyTorch model:")
    model(pos, vel, mass, dt)
    print("--------------------------\n")

    print("--------------------------")
    print("Exporting the model...")
    ov_model = ov.convert_model(model, example_input=(pos, vel, mass, dt))

    print("--------------------------")
    print("Saving the model...")
    model_path = f"nbody{n_bodies}_model_{datatype}.xml"
    ov.save_model(ov_model, model_path, compress_to_fp16=compress_fp16)

    print("--------------------------")
    print("Loading and compiling the model...")
    core = ov.Core()
    compiled_model = core.compile_model(model_path, device_name="AUTO")

    print("--------------------------")
    print("Testing the OpenVINO model...")
    compiled_model([pos, vel, mass, dt])
    print("+++ OK +++")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="python nbodyConversion.py n_bodies datatype"
    )
    parser.add_argument("n_bodies", type=int, help="number of particles")
    parser.add_argument("datatype", type=str, help="datatype: fp32/fp16")
    args = parser.parse_args()

    if args.n_bodies <= 0:
        parser.error("n_bodies must be positive")
    main(args.n_bodies, args.datatype)
