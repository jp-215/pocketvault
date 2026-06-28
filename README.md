# PocketVault

A **private, self-hosted photo vault with local multimodal RAG.** Your photos, the
search index, and the AI models all live on your own machine — a phone is just a
thin client over your private network. No cloud, nothing leaves the box.

It's a [RAG](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) pipeline
with **photos as the documents**:

```
upload -> thumbnail -> llava (description + OCR) -> nomic-embed vector -> SQLite
search -> embed query -> cosine similarity over photo vectors -> ranked photos
ask    -> retrieve best photo -> llava answers the question from that image
```

Built to run comfortably on an 8 GB Jetson Orin (or any Linux box) with
[Ollama](https://ollama.com).

## Features

- **Semantic search** — find photos by meaning: *"whiteboard,"* *"receipt,"* *"dog at the beach."*
- **Ask (visual RAG)** — ask a question, get an answer read off the matching photo
  (*"how much was that receipt?"* → *"$47.32"*).
- **Similar photos** — nearest-neighbour any image.
- **OCR** — in-image text (signs, receipts, screenshots) is transcribed and searchable.
- **EXIF capture date.**
- **Installable PWA** — *Add to Home Screen* gives a fullscreen, icon-on-homescreen
  app with no URL bar. Mobile-first, accessible (safe-area insets, touch targets,
  reduced-motion, focus rings, ARIA).
- **WebDAV (read-only)** — mount the vault in the iOS/macOS Files app at `/dav/`.
- **HEIC** ingest when the optional `pillow-heif` package is installed.
- **Private by design** — bind it to a Tailscale/VPN IP; it's same-origin so there's
  no CORS and the model server never needs to be exposed.

## Requirements

- Python 3.10+ with **numpy** and **Pillow** (stdlib for everything else)
- [Ollama](https://ollama.com) running with two models:
  ```sh
  ollama pull llava:7b           # vision: captions + OCR
  ollama pull nomic-embed-text   # text embeddings
  ```
- *(optional)* `pillow-heif` for iPhone HEIC files:
  `python3 -m pip install pillow-heif`  (or `apt install python3-pillow-heif`)

## Run

```sh
# point it at your Ollama and choose where the vault lives
OLLAMA_URL=http://127.0.0.1:11434 \
PV_VAULT=~/.pocketvault \
python3 pocketvault.py --host 0.0.0.0 --port 8091
```

Then open `http://<host>:8091`. To make it private, bind `--host` to a
Tailscale/VPN address instead of `0.0.0.0`.

### Run as a service (systemd --user)

See [`pocketvault.service.example`](./pocketvault.service.example). Enable lingering
(`loginctl enable-linger $USER`) so it survives logout/reboot, then:

```sh
cp pocketvault.service.example ~/.config/systemd/user/pocketvault.service
# edit paths/IPs inside it
systemctl --user daemon-reload
systemctl --user enable --now pocketvault.service
```

## Configuration (environment variables)

| Var | Default | Meaning |
|-----|---------|---------|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL |
| `PV_VAULT` | `~/.pocketvault` | where photos / thumbs / `index.db` live |
| `PV_VISION_MODEL` | `llava:7b` | caption + OCR + ask model |
| `PV_EMBED_MODEL` | `nomic-embed-text` | embedding model |

## API

| Method / path | Purpose |
|---------------|---------|
| `POST /api/upload` | raw image body + `X-Filename` header → `{id}` |
| `GET /api/photos?limit=&offset=` | recent photos |
| `GET /api/search?q=` | semantic search |
| `GET /api/ask?q=` | visual question-answering over the best match |
| `GET /api/similar/{id}` | nearest neighbours |
| `GET /api/photo/{id}` | photo metadata (caption, ocr, dates) |
| `GET /api/status` | counts + HEIC availability |
| `GET /thumb/{id}` · `GET /photo/{id}` | thumbnail · original |
| `PROPFIND/GET /dav/` | read-only WebDAV (Files app) |

## Install as an app on iPhone

1. Connect the phone to the same private network (e.g. Tailscale).
2. Open the URL in **Safari** → **Share** → **Add to Home Screen**.
3. Launch from the home-screen icon — fullscreen, no URL bar.

For one-tap uploads from the Photos share sheet, see [`SHORTCUT.md`](./SHORTCUT.md).

## How private is it?

The query and the thumbnails travel between your devices over your own
network/VPN; that's the only hop. Embeddings, model inference, similarity search,
and the original files all happen on — and stay on — your machine. The database is
just a couple of files next to your photos; back up that folder and you've backed up
the whole vault.

## Roadmap

- CLIP true multimodal embeddings (match on pixels, skip captioning)
- WebDAV write (drag photos in from the Files app)
- Higher-res re-read for OCR/ask
- Albums via embedding clustering, perceptual-hash dedup
- Native iOS app (SwiftUI) for camera-roll auto-backup

## License

MIT
