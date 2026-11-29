# File layout

Runtime-required filenames and existing repository IDs are stable. Documentation lives in `docs/`; licenses and release history live at the root.

| Path | Role |
| --- | --- |
| `.gitattributes` | Repository documentation or metadata |
| `README.md` | Repository documentation or metadata |
| `ep1/config.json` | Per-epoch model/tokenizer configuration |
| `ep1/generation_config.json` | Per-epoch model/tokenizer configuration |
| `ep1/model.safetensors` | Model tensors |
| `ep1/tokenizer.json` | Per-epoch model/tokenizer configuration |
| `ep1/tokenizer_config.json` | Per-epoch model/tokenizer configuration |
| `ep2/config.json` | Per-epoch model/tokenizer configuration |
| `ep2/generation_config.json` | Per-epoch model/tokenizer configuration |
| `ep2/model.safetensors` | Model tensors |
| `ep2/tokenizer.json` | Per-epoch model/tokenizer configuration |
| `ep2/tokenizer_config.json` | Per-epoch model/tokenizer configuration |
| `ep3/config.json` | Per-epoch model/tokenizer configuration |
| `ep3/generation_config.json` | Per-epoch model/tokenizer configuration |
| `ep3/model.safetensors` | Model tensors |
| `ep3/tokenizer.json` | Per-epoch model/tokenizer configuration |
| `ep3/tokenizer_config.json` | Per-epoch model/tokenizer configuration |
| `docs/PROVENANCE.md` | Source relationships and known reproduction gaps |
| `CHANGELOG.md` | Versioned documentation/configuration changes |
| `LICENSE` / `NOTICE` | Governing terms and attribution |

Select `ep1`, `ep2`, or `ep3` with `subfolder=`. No checkpoint has been established as best.
