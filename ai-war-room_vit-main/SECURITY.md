# Security notes

- Never commit model/API credentials, `.env` files, Streamlit secrets, or personal screenshots.
- Image analysis defaults to the local Ollama service. Set `OLLAMA_HOST` only to a service you trust; uploaded or shared screenshots are sent to that host.
- Screen capture requires the user's browser permission and is optional. The app does not click, tap, or automate Clash of Clans.
- Keep dependencies current and review dependency changes before installing.
- If a credential was accidentally committed, revoke it immediately; deleting the file in a later commit does not remove it from Git history.

Report security issues privately to the repository owner rather than posting credentials or exploit details publicly.
