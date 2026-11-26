import React, { useMemo } from 'react';
import { useLocation, Outlet } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';

export const RouteTransition: React.FC = () => {
  const location = useLocation();
  const reduceMotion = useMemo(
    () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches,
    []
  );

  const duration = reduceMotion ? 0 : 0.2;

  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={location.pathname}
        initial={reduceMotion ? false : { opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        exit={reduceMotion ? undefined : { opacity: 0, y: -4 }}
        transition={{ duration, ease: 'easeOut' }}
        className="h-full min-h-0"
      >
        <Outlet />
      </motion.div>
    </AnimatePresence>
  );
};
