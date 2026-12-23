// Gets the data (inlined in zooguard.html, fetched in dev) and handles loading other files.
import { useEffect, useState } from 'react';
import App from './App.jsx';
import { parseReplay } from './logic/validate.js';

async function demoText() {
  const inline = document.getElementById('demo-data');
  if (inline) return inline.textContent;
  const reply = await fetch('./demo.json');
  if (!reply.ok) throw new Error('demo.json was not found. Run "python -m ai.demo".');
  return reply.text();
}

export default function Root() {
  const [loaded, setLoaded] = useState(null); // { replay, name, key }
  const [error, setError] = useState('');

  const show = (text, name) => {
    setLoaded({ replay: parseReplay(text), name, key: Date.now() });
    setError('');
  };

  useEffect(() => {
    demoText().then((text) => show(text, 'Demo run')).catch((e) => setError(e.message));
  }, []);

  const loadFile = async (file) => {
    try {
      show(await file.text(), file.name);
    } catch (e) {
      setError(`Could not load "${file.name}". ${e.message} The previous replay is still shown.`);
    }
  };

  if (!loaded) {
    return (
      <main className="boot">
        <p className="sim-label">Simulated data - not a real incident</p>
        <p role="status">{error || 'Loading the replay…'}</p>
        {error && <input type="file" accept=".json" onChange={(e) => e.target.files[0] && loadFile(e.target.files[0])} />}
      </main>
    );
  }
  return (
    <App key={loaded.key} replay={loaded.replay} name={loaded.name}
      error={error} onDismissError={() => setError('')} onFile={loadFile} />
  );
}
