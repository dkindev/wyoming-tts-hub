#!/usr/bin/env bash
set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "Error: run the script as root (sudo $0)"
    exit 1
fi

WORKSPACE_DIR=$(find /workspaces -maxdepth 1 -mindepth 1 -type d | head -n 1)

if [ -z "$WORKSPACE_DIR" ]; then
    echo "Error: project folder not found in /workspaces"
    exit 1
fi

usermod -aG vscode opencode
chown -R opencode:opencode /home/opencode
echo "umask 002" > /home/opencode/.profile
chown opencode:opencode /home/opencode/.profile

chown -R vscode:vscode "$WORKSPACE_DIR"
chmod -R g+rwX "$WORKSPACE_DIR"
find "$WORKSPACE_DIR" -type d -exec chmod g+s {} +

[ -d "$WORKSPACE_DIR/.devcontainer" ] && chmod -R o-rwx,g-w "$WORKSPACE_DIR/.devcontainer"
[ -d "$WORKSPACE_DIR/.opencode" ] && chmod -R o-rwx,g-w "$WORKSPACE_DIR/.opencode"
[ -f "$WORKSPACE_DIR/Makefile" ] && chmod 640 "$WORKSPACE_DIR/Makefile"

if [ -d "$WORKSPACE_DIR/.git" ]; then
    chmod -R g+rwX "$WORKSPACE_DIR/.git"
    find "$WORKSPACE_DIR/.git" -type d -exec chmod g+s {} +
    [ -d "$WORKSPACE_DIR/.git/hooks" ] && chmod -R o-rwx,g-w "$WORKSPACE_DIR/.git/hooks"
    [ -f "$WORKSPACE_DIR/.git/config" ] && chmod o-rwx,g-w "$WORKSPACE_DIR/.git/config"
fi

runuser -u opencode -- git config --global --replace-all safe.directory "$WORKSPACE_DIR"
runuser -u opencode -- git config --global user.name "OpenCode Agent"
runuser -u opencode -- git config --global user.email "opencode@local"

[ -f "$WORKSPACE_DIR/.env" ] && chmod 600 "$WORKSPACE_DIR/.env"
[ -f "$WORKSPACE_DIR/.env.test" ] && chmod 640 "$WORKSPACE_DIR/.env.test"

UV_SHARED_CACHE="/var/cache/uv"
mkdir -p "$UV_SHARED_CACHE"
chown -R vscode:vscode "$UV_SHARED_CACHE"
chmod -R 2775 "$UV_SHARED_CACHE"

VSCODE_ZSHRC="/home/vscode/.zshrc"
if [ -f "$VSCODE_ZSHRC" ]; then
    grep -qxF 'umask 002' "$VSCODE_ZSHRC" || echo 'umask 002' >> "$VSCODE_ZSHRC"
    grep -qxF 'export UV_CACHE_DIR="/var/cache/uv"' "$VSCODE_ZSHRC" || echo 'export UV_CACHE_DIR="/var/cache/uv"' >> "$VSCODE_ZSHRC"

    ALIAS_LINE="alias agent=\"sudo -u opencode -H env UV_CACHE_DIR=/var/cache/uv VIRTUAL_ENV=${WORKSPACE_DIR}/.venv PATH=/home/opencode/.opencode/bin:/usr/local/py-utils/bin:${WORKSPACE_DIR}/.venv/bin:\$PATH sh -c 'umask 002 && exec opencode'\""
    grep -qxF "$ALIAS_LINE" "$VSCODE_ZSHRC" || echo "$ALIAS_LINE" >> "$VSCODE_ZSHRC"
fi
