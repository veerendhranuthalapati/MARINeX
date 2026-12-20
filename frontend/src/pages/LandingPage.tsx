import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowDown, ArrowRight, ArrowUpRight, Compass, Layers3, Menu, Radio, Satellite, ScanLine, X } from 'lucide-react';
import { readLastWorkspaceView } from '../config/shellNav';
import { useFitWordmark } from '../hooks/useFitWordmark';
import './landing.css';

const capabilities = [
  { number: '01', name: 'Satellite detection', detail: 'Explore radar scenes and review potential surface anomalies.', icon: Satellite, link: '/detection' },
  { number: '02', name: 'Drift intelligence', detail: 'Explore modeled movement and the uncertainty around an origin.', icon: Layers3, link: '/intelligence/drift' },
  { number: '03', name: 'Vessel context', detail: 'Bring AIS tracks and vessel activity into the investigation.', icon: Radio, link: '/intelligence/ais' },
  { number: '04', name: 'Evidence & review', detail: 'Trace the evidence, limitations, and decisions behind a case.', icon: ScanLine, link: '/evidence' },
];

export const LandingPage: React.FC = () => {
  const [menuOpen, setMenuOpen] = useState(false);
  const workspaceTo = readLastWorkspaceView();
  const heroBox = useRef<HTMLDivElement>(null);
  const heroMark = useRef<HTMLHeadingElement>(null);
  const closeBox = useRef<HTMLDivElement>(null);
  const closeMark = useRef<HTMLAnchorElement>(null);
  useFitWordmark(heroMark, heroBox);
  useFitWordmark(closeMark, closeBox);

  return (
    <div className="landing" id="top">
      <header className="land-nav">
        <a href="#top" className="land-brand" aria-label="MARINeX home">
          <span className="land-brand-mark"><Compass size={18} strokeWidth={1.6} /></span>
          <span>MARIN<span>e</span>X<small>MARITIME INTELLIGENCE</small></span>
        </a>
        <nav className={`land-links ${menuOpen ? 'is-open' : ''}`} aria-label="Main navigation">
          <a href="#approach" onClick={() => setMenuOpen(false)}>Approach</a>
          <a href="#capabilities" onClick={() => setMenuOpen(false)}>Capabilities</a>
          <a href="#workflow" onClick={() => setMenuOpen(false)}>How it works</a>
          <a href="#about" onClick={() => setMenuOpen(false)}>About</a>
        </nav>
        <Link className="land-nav-cta" to={workspaceTo}>Open workspace <ArrowUpRight size={15} /></Link>
        <button className="land-menu" type="button" aria-label={menuOpen ? 'Close menu' : 'Open menu'} aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>{menuOpen ? <X /> : <Menu />}</button>
      </header>

      <main>
        <section className="land-hero" aria-labelledby="land-title">
          <div className="land-hero-meta land-enter"><span><i /> MARITIME INTELLIGENCE PLATFORM</span><span>BUILT FOR A CLEARER PICTURE</span></div>
          <div className="land-wordmark-box" ref={heroBox}>
            <h1 id="land-title" className="land-wordmark land-enter" ref={heroMark}>MARIN<span>e</span>X<span className="land-wordmark-period">.</span></h1>
          </div>
          <div className="land-hero-bottom land-enter">
            <p>See the ocean.<br /><em>Understand the story.</em></p>
            <div className="land-hero-desc"><p>Satellite imagery, vessel activity, and environmental context brought together for more informed maritime investigations.</p><a href="#approach" className="land-text-link">Explore the platform <ArrowDown size={15} /></a></div>
          </div>
          <div className="land-hero-image land-enter" role="img" aria-label="Illustrative aerial view of the ocean and a vessel">
            <div className="land-image-top"><span>THE OCEAN IS A BIG PLACE.</span><span>LOOK CLOSER &nbsp; ↗</span></div>
            <div className="land-image-bottom"><span>AN ILLUSTRATIVE VIEW</span><span>OBSERVE &nbsp; / &nbsp; CONNECT &nbsp; / &nbsp; UNDERSTAND</span></div>
            <div className="land-image-cross" aria-hidden="true">+</div>
          </div>
        </section>

        <section className="land-intro land-container" id="approach">
          <div className="land-eyebrow"><span className="land-dot" /> THE BIGGER PICTURE <span>01 / 04</span></div>
          <div className="land-intro-grid"><p className="land-side-note">A clearer view of<br />what’s happening at sea.</p><div><h2>The ocean tells a story.<br /><span>We help you piece it together.</span></h2><div className="land-intro-copy"><p>Maritime investigations involve a lot of moving pieces. MARINeX brings them into one workspace, so analysts can explore the context behind a potential incident.</p><Link to={workspaceTo} className="land-round-link"><span>Explore the workspace</span><span className="land-arrow"><ArrowUpRight size={18} /></span></Link></div></div></div>
        </section>

        <section className="land-capabilities" id="capabilities">
          <div className="land-container"><div className="land-eyebrow light"><span className="land-dot" /> WHAT WE BRING TOGETHER <span>02 / 04</span></div>
            <div className="land-section-heading"><h2>From signals<br /><em>to understanding.</em></h2><p>One connected workflow.<br />A more complete perspective.</p></div>
            <div className="land-cap-list">{capabilities.map(({ number, name, detail, icon: Icon, link }) => (
              <Link className="land-cap-row" to={link} key={name}>
                <span className="land-cap-num">{number} /</span>
                <span className="land-cap-name">{name}</span>
                <span className="land-cap-detail">{detail}</span>
                <span className="land-cap-icon"><Icon size={22} strokeWidth={1.3} /><span className="land-cap-arrow"><ArrowUpRight size={17} /></span></span>
              </Link>
            ))}</div>
            <p className="land-cap-note">Designed to support analyst review. Outputs require independent verification.</p>
          </div>
        </section>

        <section className="land-workflow land-container" id="workflow"><div className="land-eyebrow"><span className="land-dot" /> THE WORKFLOW <span>03 / 04</span></div><div className="land-workflow-head"><h2>Follow the evidence,<br /><em>not assumptions.</em></h2><p>From a satellite scene to an investigative view, keep the context visible at every step.</p></div><div className="land-steps"><article><span>01 / OBSERVE</span><h3>Start with a signal.</h3><p>Explore satellite scenes and examine potential slick detections.</p><ArrowUpRight size={20} /></article><article><span>02 / CONNECT</span><h3>Bring in context.</h3><p>Consider drift, environmental data, and vessel tracks together.</p><ArrowUpRight size={20} /></article><article><span>03 / REVIEW</span><h3>Keep the full picture.</h3><p>Review supporting evidence, uncertainty, and gaps before drawing conclusions.</p><ArrowUpRight size={20} /></article></div></section>

        <section className="land-closing" id="about"><div className="land-container"><div className="land-eyebrow"><span className="land-dot" /> MADE FOR THE WORK THAT MATTERS <span>04 / 04</span></div><div className="land-closing-content"><div><p>THE SEA IS COMPLEX.</p><h2>Clarity starts<br /><em>with context.</em></h2></div><div className="land-closing-aside"><p>MARINeX helps bring observations and investigative tools together. A starting point for better questions, not a shortcut to certainty.</p><Link to={workspaceTo} className="land-primary-btn">Enter the workspace <ArrowRight size={17} /></Link></div></div><div className="land-footer"><div className="land-footer-logo-box" ref={closeBox}><a href="#top" className="land-footer-logo" ref={closeMark}>MARIN<span>e</span>X<span>.</span></a></div><div><span>MARITIME INTELLIGENCE</span><span>DESIGNED FOR INVESTIGATION</span></div><a href="#top" className="land-back">BACK TO TOP ↑</a></div></div></section>
      </main>
    </div>
  );
};
