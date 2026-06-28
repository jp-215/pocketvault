# iOS Shortcut — one-tap upload to PocketVault

A tiny Shortcut that adds a **"Save to Vault"** action to the iOS share sheet, so you
can send photos straight from the Photos app into your vault. No App Store, no Mac.

> Replace `http://YOUR-HOST:8091` below with your server (e.g. your Tailscale IP).

## Build it (Shortcuts app → ➕ new shortcut)

1. **Receive** *Images* from *Share Sheet*
   - Tap the shortcut's settings (ⓘ) → **Show in Share Sheet** → accept **Images**.
2. Add **Repeat with Each** (input: *Shortcut Input*). Inside the loop:
   3. **Get Contents of URL**
      - **URL:** `http://YOUR-HOST:8091/api/upload`
      - **Method:** `POST`
      - **Request Body:** `File` → select **Repeat Item**
      - **Headers:**
        - `X-Filename` = `Repeat Item` *(or any name, e.g. `photo.jpg`)*
        - `Content-Type` = `image/jpeg`
4. *(optional)* After the loop, add **Show Notification** → "Uploaded to PocketVault".
5. Name it **Save to Vault** and pick an icon.

## Use it

In **Photos**, select one or more images → **Share** → **Save to Vault**. They upload
and start indexing; open the PocketVault app to search them.

## Notes

- The server accepts a **raw image body** with an `X-Filename` header (no multipart).
- Max 60 MB per file.
- HEIC: if your server doesn't have `pillow-heif` installed, set
  *Settings → Camera → Formats → Most Compatible* so the camera shoots JPEG, or add
  a **Convert Image → JPEG** action before the upload step.
- You must be on the same private network/VPN as the server for the upload to reach it.
