#!/usr/bin/env bash
set -euo pipefail

if [[ "$(id -u)" != 0 ]]; then
    exec sudo -n /usr/local/bin/clumsy-sshd "$@"
fi
if [[ ! -s /run/clumsy-ssh/authorized_keys ]]; then
    echo "Mount a public-key file read-only at /run/clumsy-ssh/authorized_keys." >&2
    exit 1
fi
install -d -m 0755 /run/sshd
install -m 0644 /run/clumsy-ssh/authorized_keys /run/sshd/clumsy_authorized_keys
install -d -m 0700 /var/lib/clumsy-ssh
if [[ ! -f /var/lib/clumsy-ssh/ssh_host_ed25519_key ]]; then
    ssh-keygen -q -t ed25519 -N '' -f /var/lib/clumsy-ssh/ssh_host_ed25519_key
fi
/usr/sbin/sshd -t -f /usr/local/etc/clumsy-sshd_config
exec /usr/sbin/sshd -D -e -f /usr/local/etc/clumsy-sshd_config
