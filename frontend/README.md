# VeriSpeak Frontend

RTL React + TypeScript auth gate and chat UI for the VeriSpeak API.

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

## Authentication

The UI has no guest chat. It starts on an authentication gate with three login
modes:

- **Password** — verifies `password_hash`, trusts the current device, and
  creates a bearer session.
- **PIN** — verifies `pin_hash` only when the same `(device_id, speaker_id)`
  pair was trusted by password login. Three wrong attempts revoke trust.
- **Voice** — uploads a sample to `/auth/login-voice` and compares the
  ECAPA-TDNN embedding with the enrolled voice.

A new speaker can register through the enrollment form with a voice sample, a
password of at least four characters, and a strict four-digit PIN. Rotating an
existing user's credentials requires that user to be signed in first.

The browser generates a unique `device_id` and persists it in `localStorage`.
The access token is stored in `sessionStorage`, validated with
`GET /auth/session` on load, and cleared on logout or a 401 response.

An authenticated user can permanently delete the account from a confirmation
control in the session bar. This calls `DELETE /auth/account`, clears the local
session, and returns to the login screen.

Demo credentials are shown only in non-production builds:

| Speaker | Password | PIN |
|---|---|---|
| `user_001` | `demo1234` | `1234` |
| `user_002` | `demo5678` | `5678` |

## Features

- Persian RTL chat with a clean default user view after sign-in.
- Debug Mode toggle showing compact `route_used`, `tools_called`, `sources`,
  and `latency_ms` badges under assistant replies.
- Debug metadata for API URL, truncated session/device IDs, and auth method.
- Ticket creation returns a confirmation card. The confirm button resends the
  request with `confirm_action=true` and the server-issued `idempotency_key`,
  so double clicks cannot create duplicate tickets.

## Build

```bash
npm run build
```

`npm run build` runs `tsc --noEmit` first, so TypeScript errors fail the build.
