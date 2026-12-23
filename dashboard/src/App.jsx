import { useEffect, useState } from 'react';
import Story from './story/Story.jsx';
import Mission from './mission/Mission.jsx';
import useMediaQuery from './hooks/useMediaQuery.js';
import { usePrepared } from './hooks/useMoment.js';

const pageNow = () => (window.location.hash.startsWith('#mission') ? 'mission' : 'story');

export default function App({ replay, name, error, onDismissError, onFile }) {
  const reduced = useMediaQuery('(prefers-reduced-motion: reduce)');
  const prepared = usePrepared(replay);
  const [page, setPage] = useState(pageNow);
  useEffect(() => {
    const change = () => { setPage(pageNow()); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);
  const shared = { replay, prepared, reduced };
  return (
    <>
      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button type="button" onClick={onDismissError}>Close</button>
        </div>
      )}
      {page === 'story' ? <Story {...shared} /> : <Mission {...shared} name={name} onFile={onFile} />}
    </>
  );
}
