# Oil Spill Attribution System: web app

React 19, TypeScript, Vite and Tailwind. It shows what the FastAPI backend
(`../backend/main.py`) serves and holds no case data of its own.

```
npm ci
npm run dev      # http://localhost:3000, needs the backend on port 8000
npm run lint     # type-check
npm run build
```

Start the backend from the repo root first; see the main [README](../README.md).

- `src/App.tsx`: loads the cases and switches views
- `src/components/`: one file per panel or dialog
- `src/lib/api.ts`: every request to the backend
- `src/index.css`: colour and type tokens, and the print rules

The dev server listens on localhost only. There is no login, so do not expose it.

Two rules for text on screen: numbers about the method come from
`/api/methodology`, which reads the Python constants, and a vessel is always a
lead to check, never the source.
