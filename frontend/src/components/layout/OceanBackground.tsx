import React, { useState } from 'react';

const PLACEHOLDER =
  'data:image/webp;base64,UklGRkIAAABXRUJQVlA4IDYAAADwAgCdASoYAA4APu1iqU2ppaOiMAgBMB2JYwCw7C5JAAD+73yY2LBltqk7DAy+4setXPJpgAA=';

export const OceanBackground: React.FC = () => {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);

  return (
    <div className="ocean-bg" aria-hidden>
      <div className="ocean-bg-fallback" />
      {!failed && !loaded && (
        <div className="ocean-bg-placeholder" style={{ backgroundImage: `url("${PLACEHOLDER}")` }} />
      )}
      {!failed && (
        <picture>
          <source media="(max-width: 767px)" type="image/avif" srcSet="/theme/ocean-960.avif" />
          <source media="(max-width: 767px)" type="image/webp" srcSet="/theme/ocean-960.webp" />
          <source type="image/avif" srcSet="/theme/ocean-1920.avif" />
          <img
            className={`ocean-bg-image${loaded ? ' is-loaded' : ''}`}
            src="/theme/ocean-1920.webp"
            alt=""
            onLoad={() => setLoaded(true)}
            onError={() => setFailed(true)}
          />
        </picture>
      )}
      <div className="ocean-bg-overlay" />
      <div className="ocean-bg-highlight" />
    </div>
  );
};
