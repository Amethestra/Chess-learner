# Chess Learner — Android edition (PWA)

This is an Android-friendly, installable web app designed for modern Chrome, including the Samsung Galaxy S24.

## Install on your S24

This project must be served from an HTTPS website for Android Chrome to offer installation and offline service-worker support. It cannot be installed by simply opening `index.html` from the ZIP.

### Easiest route
1. Upload the contents of this folder to a static HTTPS host such as GitHub Pages, Netlify, or Cloudflare Pages.
2. Open the resulting HTTPS address in Chrome on your S24.
3. Open Chrome's ⋮ menu and choose **Add to Home screen** or **Install app**.
4. Launch Chess Learner from the home screen. After the first successful load, the app shell and chess rules library are cached for offline use.

No Android app-store account or native APK is required.

## Notes
- Training is performed locally in the browser using JavaScript.
- Model weights and statistics are stored in IndexedDB on the S24.
- Clearing Chrome site data will erase the learned model.
- This is an experimental proof of concept, not a strong chess engine. It begins with random weights and does not use Stockfish.
- The browser edition uses a deliberately small, simplified learning rule. It is not algorithmically equivalent to the desktop PyTorch prototype and should be treated as a mobile experiment.
- Keep the app open while playing; background suspension can pause it.
