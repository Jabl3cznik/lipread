# Rights and attribution

**Original Lipread contributions have no license grant pending rights review.** Public access does not imply permission to reuse or distribute those contributions. Please hold code submissions until contribution terms are settled. Feedback and reproducible bug reports are welcome.

- The application incorporates [Chaplin](https://github.com/amanvirparhar/chaplin) at the [recorded revision](third_party/CHAPLIN_COMMIT). Its [MIT notice](third_party/CHAPLIN_LICENSE) remains in force for that material.
- Imperial College London and ESPnet model components in `pipelines/` and `espnet/` retain their upstream notices and [Apache License 2.0](third_party/Apache-2.0.txt). Lipread adapts these components for local inference, including checkpoint loading and error handling. See Git history for modifications.
- [Visual model](https://huggingface.co/Amanvir/LRS3_V_WER19.1) and [language model](https://huggingface.co/Amanvir/lm_en_subword) weights are downloaded separately. The project documents the LRS3-trained weights as **non-commercial research only**. Check upstream terms before use. No rights to weights, training data or personal recordings are granted here.
- Personalization downloads an Auto-AVSR tokenizer separately. Optional Whisper and text models have their own upstream terms.
