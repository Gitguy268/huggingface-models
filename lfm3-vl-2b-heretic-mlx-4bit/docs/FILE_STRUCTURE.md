# File layout

Runtime-required filenames and existing repository IDs are stable. Documentation lives in `docs/`; licenses and release history live at the root.

| Path | Role |
| --- | --- |
| `.gitattributes` | Repository documentation or metadata |
| `README.md` | Repository documentation or metadata |
| `chat_template.jinja` | Tokenization and prompt formatting |
| `config.json` | Runtime configuration |
| `configuration_lfm3.py` | Upstream custom model/processor implementation |
| `configuration_lfm3_vl.py` | Upstream custom model/processor implementation |
| `generation_config.json` | Runtime configuration |
| `image_processing_lfm3_vl.py` | Upstream custom model/processor implementation |
| `lfm3_conv.py` | Upstream custom model/processor implementation |
| `model.safetensors` | Model tensors |
| `model.safetensors.index.json` | Repository documentation or metadata |
| `modeling_lfm3.py` | Upstream custom model/processor implementation |
| `modeling_lfm3_vl.py` | Upstream custom model/processor implementation |
| `processing_lfm3_vl.py` | Upstream custom model/processor implementation |
| `processor_config.json` | Runtime configuration |
| `tokenizer.json` | Tokenization and prompt formatting |
| `tokenizer_config.json` | Tokenization and prompt formatting |
| `video_processing_lfm3_vl.py` | Upstream custom model/processor implementation |
| `docs/PROVENANCE.md` | Source relationships and known reproduction gaps |
| `CHANGELOG.md` | Versioned documentation/configuration changes |
| `LICENSE` / `NOTICE` | Governing terms and attribution |
