SYNTHETIC FIXTURES ONLY. No Idol, InstantMesh or Hi3D data was used.
The checkpoint has only learned 10 procedural ellipsoid objects.
See ../../VERIFICATION.md.
To reproduce inference from the project directory:
bash run-local.sh generate --checkpoint examples/synthetic-smoke/synthetic-only.pt --image examples/synthetic-smoke/dataset/images/fixture-007.png --out results/demo.ply --device mps
