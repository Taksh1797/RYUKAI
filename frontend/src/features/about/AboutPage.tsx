export function AboutPage() {
  return (
    <div className="page">
      <h1>About</h1>
      <div className="about-text">
        <p>
          RYUKAI is a local, offline study assistant. Ask a question and it
          searches your imported study material; answers show the source
          document and page. No cloud services are used.
        </p>
        <h3>Data locations</h3>
        <ul>
          <li>
            Personal notes: <code>~/.ryukai/notes/</code>
          </li>
          <li>
            Imported documents: <code>~/.ryukai/docstore/</code>
          </li>
          <li>
            Source PDFs: <code>data/import/</code> (read-only)
          </li>
        </ul>
        <h3>Starting and stopping</h3>
        <p>
          Start with <code>start-ryukai.bat</code>, or from the repo root
          run <code>python -m src.study_assistant</code>. Open{' '}
          <code>http://127.0.0.1:8765/</code>. Stop with Ctrl+C in the
          terminal. If the port is busy, start with <code>--port 8766</code>{' '}
          and open that address instead.
        </p>
      </div>
    </div>
  )
}
