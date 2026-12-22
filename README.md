# scam-scanner-crypto
hallo, this is a repo about mrbeast scams or similar ( discord )

Local Python detector for crypto scam images using OpenCV (`ORB` + `RANSAC`), `pHash`/`dHash`, and Pillow (handles animated WebP decoys).

## Install
```bash
pip install opencv-python-headless numpy pillow
```

## Usage
Put your reference scam images inside images/, then run:

```python
from main import is_scam

if is_scam("https://media.discordapp.net/..."):
    print("BAN")
else:
    print("NO BAN")
```
