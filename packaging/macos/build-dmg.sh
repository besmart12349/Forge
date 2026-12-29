#!/bin/sh
# Build a drag-to-Applications Forge disk image with a custom Finder background.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
OUT=${1:-"$ROOT/Forge-0.9.0.dmg"}
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/forge-dmg.XXXXXX")
VOLUME="ForgeBuilder-$$"
MOUNT="/Volumes/$VOLUME"
RW="$STAGE/Forge-rw.dmg"
trap 'hdiutil detach "$MOUNT" >/dev/null 2>&1 || true; rm -rf "$STAGE"' EXIT INT TERM

cd "$ROOT"
sh packaging/macos/build-app.sh
mkdir -p "$STAGE/Forge/.background"
cp -R Forge.app "$STAGE/Forge/Forge.app"
ln -s /Applications "$STAGE/Forge/Applications"
sips -s format jpeg -s formatOptions 90 -z 500 890 packaging/macos/dmg-background.jpg --out "$STAGE/Forge/.background/background.jpg" >/dev/null

hdiutil create -format UDRW -volname "$VOLUME" -srcfolder "$STAGE/Forge" "$RW"
hdiutil attach -readwrite -noverify -noautoopen "$RW"

# Give Finder the familiar app-to-Applications layout and image background.
osascript <<APPLESCRIPT
tell application "Finder"
  tell disk "$VOLUME"
    open
    set theWindow to container window
    set current view of theWindow to icon view
    set toolbar visible of theWindow to false
    set statusbar visible of theWindow to false
    set bounds of theWindow to {120, 120, 1010, 620}
    set opts to the icon view options of theWindow
    set icon size of opts to 96
    set arrangement of opts to not arranged
    set background picture of opts to file ".background:background.jpg"
    set position of item "Forge.app" of theWindow to {250, 260}
    set position of item "Applications" of theWindow to {640, 260}
    update without registering applications
    delay 2
    close
  end tell
end tell
APPLESCRIPT

diskutil rename "$MOUNT" Forge
MOUNT=/Volumes/Forge
hdiutil detach -quiet "$MOUNT"
hdiutil convert "$RW" -quiet -ov -format UDZO -imagekey zlib-level=9 -o "$OUT"
echo "Built $OUT"
