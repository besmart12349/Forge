#!/bin/sh
# Sign + notarize Forge.app so Gatekeeper allows it without a bypass.
# RUN THIS ON A MAC, with Xcode command-line tools installed.
# It does NOT work on Linux, and it does NOT work without a paid
# Apple Developer Program account + a Developer ID certificate.
#
# 1. A parent/guardian enrolls in the Apple Developer Program ($99/year)
#    — under-18s cannot enroll in their own name; a parent/guardian
#    enrolls with their Apple account and shares it under supervision.
# 2. On the Mac, in Xcode → Settings → Accounts, add that Apple ID and
#    download the "Developer ID Application" certificate into the keychain.
# 3. Store a notarytool keychain profile once (no password in the script):
#      xcrun notarytool store-credentials "ForgeNotary" \
#        --apple-id "<apple-id>" --team-id "<TEAMID>" --password "<app-specific-password>"
#    (Create the app-specific password at appleid.apple.com, under
#    Sign-In and Security → App-Specific Passwords.)
# 4. Run:
#      DEVELOPER_ID="Developer ID Application: <Name> (<TEAMID>)" \
#      NOTARY_PROFILE="ForgeNotary" \
#      sh packaging/macos/sign-and-notarize.sh
#
# Output: ./Forge-0.3.0.dmg — signed, notarized, and stapled. Anyone can
# double-click the app inside it; Gatekeeper will allow it.
set -e
cd "$(dirname "$0")/../.."
: "${DEVELOPER_ID:?Set DEVELOPER_ID to your Developer ID Application identity}"
: "${NOTARY_PROFILE:?Set NOTARY_PROFILE to your notarytool keychain profile}"

sh packaging/macos/build-app.sh

echo "Signing Forge.app..."
codesign --deep --force --options runtime \
  --entitlements packaging/macos/entitlements.plist \
  --sign "$DEVELOPER_ID" Forge.app
codesign --verify --deep --strict --verbose=2 Forge.app

echo "Notarizing Forge.app..."
xcrun notarytool submit Forge.app --keychain-profile "$NOTARY_PROFILE" --wait
xcrun stapler staple Forge.app

echo "Building signed DMG..."
rm -f Forge-0.3.0.dmg
hdiutil create -volname Forge -srcfolder Forge.app -ov -format UDZO Forge-0.3.0.dmg
codesign --force --sign "$DEVELOPER_ID" Forge-0.3.0.dmg
echo "Notarizing DMG..."
xcrun notarytool submit Forge-0.3.0.dmg --keychain-profile "$NOTARY_PROFILE" --wait
xcrun stapler staple Forge-0.3.0.dmg
echo "Done: ./Forge-0.3.0.dmg is signed, notarized, and stapled."
