# File layout

Runtime-required filenames and existing repository IDs are stable. Documentation lives in `docs/`; licenses and release history live at the root.

| Path | Role |
| --- | --- |
| `.gitattributes` | Repository documentation or metadata |
| `README.md` | Repository documentation or metadata |
| `chat_template.jinja` | Tokenization and prompt formatting |
| `config.json` | Runtime configuration |
| `generation_config.json` | Runtime configuration |
| `model.safetensors` | Model tensors |
| `processor_config.json` | Runtime configuration |
| `tokenizer.json` | Tokenization and prompt formatting |
| `tokenizer_config.json` | Tokenization and prompt formatting |
| `docs/PROVENANCE.md` | Source relationships and known reproduction gaps |
| `CHANGELOG.md` | Versioned documentation/configuration changes |
| `LICENSE` / `NOTICE` | Governing terms and attribution |
