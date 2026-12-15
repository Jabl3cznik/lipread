# Security policy

## Supported versions

Lipread has no tagged releases yet. Security fixes are made on the `main` branch.

## Reporting a vulnerability

Please **do not** report vulnerabilities in public issues.

1. Use GitHub's private reporting: **Security → Report a vulnerability** on the repository page.
2. If private reporting is unavailable, open a public issue that asks for a private contact channel, without describing the vulnerability.

Include the affected commit or version, your operating system, and a minimal **synthetic** example. Remove credentials, private paths and any identifying media before sending.

## Scope and known limitations

- **Untrusted files.** Use only trusted profiles, model weights and benchmark caches. Some research utilities in `tools/` deserialize local files.
- **Model downloads.** `python -m lipread.download` checks fixed SHA-256 digests for the weights and the tokenizer. For JSON configuration files, it compares the Git object ID from the upstream repository tree and validates the file's structure. These IDs follow the current upstream branch, so they do not protect against a compromised publisher.
- **Typing into other windows.** Lipread types into whichever window has focus. Keep the camera window visible while recording, and avoid password fields and terminals.
- **Temporary files.** A crash or forced shutdown may leave clips in a folder whose name starts with `lipread_`, in the system temporary directory. Close Lipread before inspecting or deleting it.
- **Text cleanup.** `--cleanup` sends text to the configured Ollama server. Check its address before enabling it.
