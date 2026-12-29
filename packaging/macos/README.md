# Forge.app packaging (macOS, universal)

Forge is a Python web app. Forge.app uses a universal native macOS launcher
to start and supervise the Python backend, then opens the local Forge UI in
your browser. No Terminal window opens.

- Double-click **Forge.app**: it copies itself to
  `~/Library/Application Support/Forge/app`, creates its venv, installs
  dependencies, starts the server on http://127.0.0.1:8765, and opens your
  browser.
- Closing the browser tab alone does not stop the server. To stop Forge,
  quit its `python3.11` launcher process in Activity Monitor.
- Your datasets, runs, models and exports live in
  `~/Library/Application Support/Forge/app/forge-data` and survive updates.

## Universal, MLX only on Apple Silicon

The bundle is architecture-neutral Python and launches on Apple Silicon
and Intel Macs. `requirements.txt` already gates `mlx-lm` to
`Darwin + arm64`, so:

- **Apple Silicon:** full Forge, including MLX local training.
- **Intel:** Forge runs, but MLX training is unavailable — use Ollama or
  remote engines. That is an MLX hardware limit, not an app limit.

The app icon is the Foundation logo (`AppIcon.icns`, built from
`assets/foundation-mark.png`; stored here as base64 text so it can live
in Git alongside the launcher).

## Build the app and DMG

```sh
sh packaging/macos/build-app.sh
sh packaging/macos/build-dmg.sh
```

The first command produces `./Forge.app`; the second produces
`./Forge-0.9.0.dmg` with a drag-to-Applications layout and the image in
`dmg-background.jpg` as the Finder background. The launcher supports Apple
silicon and Intel Macs. Forge stores its runtime source, virtual environment,
and user data under `~/Library/Application Support/Forge/`.

The app and DMG are not signed or notarized, so macOS may block the first
launch. A Developer ID signature and Apple notarization are needed for a
Gatekeeper-approved public download.

Requires Python 3.11+ on the Mac. If it is missing, Forge shows a dialog
pointing at python.org's installer.

## Signing + notarizing (so Gatekeeper allows it)

The unsigned app triggers "Apple could not verify Forge is free of
malware" — that is Gatekeeper, not malware. The bypass is Control-click →
Open, once. The permanent fix is Developer ID signing + notarization,
which cannot be done from Linux and cannot be done without:

- A paid Apple Developer Program account ($99/year). Under-18s cannot
  enroll in their own name — a parent/guardian enrolls with their Apple
  account and shares it under supervision.
- A "Developer ID Application" certificate in the Mac's keychain
  (Xcode → Settings → Accounts).
- A notarytool keychain profile (see `sign-and-notarize.sh` header).

Once those exist, on a Mac:

```sh
DEVELOPER_ID="Developer ID Application: <Name> (<TEAMID>)" \
NOTARY_PROFILE="ForgeNotary" \
sh packaging/macos/sign-and-notarize.sh
```

That signs the app with the hardened runtime + the entitlements in
`entitlements.plist`, notarizes it, staples it, builds a signed DMG,
notarizes and staples the DMG too. The resulting
`Forge-0.9.0.dmg` opens on any Mac with no Gatekeeper bypass.
