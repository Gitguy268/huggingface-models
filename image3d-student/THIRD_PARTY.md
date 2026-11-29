# License scope and external components

The Apache-2.0 license covers this project's original source, documentation, procedural data and synthetic-only checkpoint.
It does not replace the terms of third-party packages, pretrained teachers, or separately downloaded encoders.

| Component | Treatment |
|---|---|
| Idol SDK | Optional dependency pinned to `4702a7f00850e34b6e83a2170cc123c3e9570744`; Apache-2.0 attribution retained |
| InstantMesh | External teacher reference/import; no upstream weights or implementation bundled |
| Hi3D v1.0 | External teacher reference/import; its custom license is not replaced by this license |
| DINOv3 / FLUX.2-dev VAE | Gated, separately downloaded encoder dependencies with their own terms |
| PyTorch, NumPy, Pillow, SciPy, trimesh, plyfile | Installed dependencies; each retains its own license |

The supplied checkpoint was trained on generated ellipsoid fixtures only. It contains no distilled Idol,
InstantMesh or Hi3D training. A future teacher-trained checkpoint requires its own provenance and license assessment.

Sources: [Idol SDK license](https://github.com/speridlabs/idol-sdk/blob/4702a7f00850e34b6e83a2170cc123c3e9570744/LICENSE),
[Hi3D](https://huggingface.co/hi3d-official/Hi3Dv1.0), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
