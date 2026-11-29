# Third-party scope

This training kit extends Lucasgitguy-co/image3d-student, Apache-2.0. The original
checkpoint is downloaded separately. No new trained weights are bundled in the kit.

Optional Idol SDK integration is inherited from the original project, pinned to
`4702a7f00850e34b6e83a2170cc123c3e9570744`; its Apache notice is retained in
`licenses/Idol-APACHE-2.0.txt`. The Mac recipe does not install or run Idol, Hi3D,
InstantMesh, Hunyuan, or gated encoders. Their weights are not redistributed.

Dependencies retain their respective licenses. Third-party dataset terms are
documented in DATASETS.md; per-asset attribution is generated during preparation
and copied into any published release. Code licensing does not relicense datasets.
