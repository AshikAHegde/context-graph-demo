# Share a local demo

1. Start the backend and frontend locally (`make dev`). Confirm the backend at `http://localhost:8000/health` is healthy.
2. Keep `NEXT_PUBLIC_API_URL` unset. The frontend uses a same-origin Next.js proxy to reach the local backend; restart the frontend after config changes.
3. Start one temporary tunnel:

   ```bash
   cloudflared tunnel --url http://localhost:3000
   ```

4. Send your friend the `https://….trycloudflare.com` URL printed by `cloudflared`. Keep the app and tunnel running while they use it.

The backend still needs a working Neo4j connection for graph data. The last local run reported a Neo4j DNS error; a tunnel will not fix that. Quick Tunnel links are temporary and public, so share only with someone you trust.
