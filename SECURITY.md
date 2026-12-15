# Security

`rue serve` is a local inference server. It binds to 127.0.0.1 by default and speaks plain HTTP without authentication unless a key is set (`--key-file`, `docs/USAGE.md`). Keep it on the loopback interface or behind a proxy that authenticates; do not expose it to a network you do not trust.
The server accepts requests that make the card run for seconds to minutes, and a kernel that hangs can reset the graphics driver and with it the desktop on the same card: save your work before the first run (`AGENTS.md`).

To report a security problem, open a private security advisory on the repository on GitHub (Security tab) or, if that is not available, an issue that says only that you have a report, without details; the details follow privately. There is no commercial support and no response-time promise.
