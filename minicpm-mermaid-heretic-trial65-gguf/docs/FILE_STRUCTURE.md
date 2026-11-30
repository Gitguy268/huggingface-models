# File layout

Runtime-required filenames and existing repository IDs are stable. Documentation lives in `docs/`; licenses and release history live at the root.

| Path | Role |
| --- | --- |
| `.gitattributes` | Repository documentation or metadata |
| `README.md` | Repository documentation or metadata |
| `mmproj-model-f16.gguf` | Vision encoder/projector |
| `model-Q4_K_M.gguf` | Language-model weights |
| `model-f16.gguf` | Language-model weights |
| `docs/PROVENANCE.md` | Source relationships and known reproduction gaps |
| `CHANGELOG.md` | Versioned documentation/configuration changes |
| `LICENSE` / `NOTICE` | Governing terms and attribution |

For image inference, pair the language-model GGUF with the matching `mmproj` file from this repository. Do not mix projector files from different model families.
