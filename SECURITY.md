# Security

**No security promise before 1.0.** Clumsy is alpha software. It parses model
files and loads kernel images and vendor libraries with your privileges, and
none of that is hardened against hostile input. Give it only files you trust.
With `vendor-library` it downloads vendor SDK components, and the inference
command downloads the models you name. The
[inference server](docs/src/inference/limitations.md#http-and-local-operation)
listens on loopback by default. It supports an [optional shared bearer key](docs/src/inference/serving.md#optional-http-bearer-key)
but not TLS: keep it on loopback, using an SSH tunnel for remote clients. The container image is the
exception. Inside the container the server listens on every interface, so the
port mapping and the container's network decide who reaches it: the
[compose files](deploy/inference/README.md) publish it on loopback only, and
`docker run -p 8000:8000` would publish it to the network. For a shared
[Open WebUI deployment](deploy/openwebui/README.md#remote-access-and-the-admin-trust-boundary),
expose only the account-mode UI through HTTPS, not the inference port.
[STATUS.md](STATUS.md) says how settled each crate is.

## Reporting a problem

Report privately through
[GitHub's vulnerability form](https://github.com/Wireless4024/clumsy-tensor/security/advisories/new).
If the form is unavailable, open an issue that says only that you have a
security report, and wait for a private channel before sharing details.

Reports are read on a best-effort basis. There is no response deadline, no
embargo process and no bounty.

## Supported versions

Only the latest commit on `main`. Nothing is backported before 1.0.
