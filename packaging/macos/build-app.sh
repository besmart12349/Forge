#!/bin/sh
# Build Forge.app from this repository checkout (run once, on a Mac).
#   sh packaging/macos/build-app.sh
# Output: ./Forge.app — double-click it afterwards; no Terminal is used
# to *run* Forge, only (optionally) to build it once here.
set -e
cd "$(dirname "$0")/../.."
rm -rf Forge.app
mkdir -p Forge.app/Contents/MacOS Forge.app/Contents/Resources/forge
cp packaging/macos/Info.plist Forge.app/Contents/Info.plist
cp packaging/macos/Forge Forge.app/Contents/Resources/ForgeLauncher.py
clang -mmacosx-version-min=13.0 -arch arm64 -arch x86_64 \
    packaging/macos/ForgeApp.c -o Forge.app/Contents/MacOS/Forge
chmod +x Forge.app/Contents/MacOS/Forge
base64 -D -i packaging/macos/AppIcon.icns.b64 -o Forge.app/Contents/Resources/AppIcon.icns
# Copy the app source, excluding build artefacts and user data.
tar --exclude=.git --exclude=__pycache__ --exclude=forge-data \
    --exclude=screenshots --exclude=.venv --exclude=Forge.app \
    --exclude=packaging -cf - . | tar -xf - -C Forge.app/Contents/Resources/forge
echo "Built ./Forge.app — drag it to Applications and double-click it."
