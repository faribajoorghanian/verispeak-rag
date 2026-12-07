# VeriSpeak Frontend

Minimal RTL React + TypeScript chat UI for `POST /ask-text`.

## Run

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The backend must be running on
<http://localhost:8000> (CORS is enabled for the Vite dev origins).

To point at another API host:

```bash
# frontend/.env.local
VITE_API_BASE_URL=http://localhost:8000
```

## Features

- Persian RTL chat with a clean default user view.
- Speaker selector (`user_001` / `user_002`).
- Debug Mode toggle showing compact `route_used`, `tools_called`, `sources`,
  and `latency_ms` badges under assistant replies.
- When Debug Mode is on, an `is_verified` checkbox exposes the unverified
  tool-access path for local security testing.
- Ticket creation returns a confirmation card. The confirm button resends the
  request with `confirm_action=true` and the server-issued `idempotency_key`,
  so double clicks cannot create duplicate tickets.

## Build

```bash
npm run build
```

`npm run build` runs `tsc --noEmit` first, so TypeScript errors fail the build.
